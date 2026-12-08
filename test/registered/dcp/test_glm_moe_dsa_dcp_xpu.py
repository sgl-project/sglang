"""Sparse-attention (DSA) decode context parallelism on Intel XPU.

The dense MLA DCP tests never reach the sparse route, where every rank selects
the same top-k from a replicated index-K cache, attends only the selected slots
it owns, and the model merges the partials by their LSE.
"""

import json
import math
import unittest
import urllib.request

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

# 4 GPUs: the class holds a dcp=1 and a dcp=2 server at once, each tp=2.
register_xpu_ci(est_time=900, suite="nightly-kernel-main-test-4-gpu-xpu", nightly=True)

# kv_lora_rank 512 and qk_rope_head_dim 64, the one MLA shape the XPU sparse
# kernel takes. Random weights, so this pins the route rather than accuracy.
MODEL_PATH = "yujiepan/glm-moe-dsa-tiny-random"

TP_SIZE = 2
DCP_SIZE = 2

_BASE_ARGS = [
    "--tp-size",
    str(TP_SIZE),
    "--device",
    "xpu",
    "--trust-remote-code",
    "--random-seed",
    "0",
    "--mem-fraction-static",
    "0.6",
    "--chunked-prefill-size",
    "2048",
    "--disable-radix-cache",
]

_PROMPTS = [
    "The capital city of France is",
    "Question: What is 17 multiplied by 23? Answer:",
    "In 1969, humans first landed on",
    # Several prefill chunks, so the sparse prefill merge runs over owned slots.
    "Summarize the following notes. "
    + "The quarterly logistics report showed no material change in throughput. " * 120,
]

# Untrained weights put the top logprobs within ~1e-3 of each other, so the
# argmax can flip on a reordered merge; the logprob itself is what is pinned.
_LOGPROB_TOL = 0.05


def _visible_xpus():
    if not is_xpu():
        return 0
    import torch

    return torch.xpu.device_count()


def _generate(base_url, prompt, max_new_tokens):
    body = {
        "text": prompt,
        "sampling_params": {"temperature": 0, "max_new_tokens": max_new_tokens},
        "return_logprob": True,
    }
    req = urllib.request.Request(
        base_url + "/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        payload = json.loads(resp.read())
    return {
        "ids": payload["output_ids"],
        "logprobs": [lp for lp, _, _ in payload["meta_info"]["output_token_logprobs"]],
        "prompt_tokens": payload["meta_info"]["prompt_tokens"],
    }


def _server_info(base_url):
    with urllib.request.urlopen(base_url + "/server_info", timeout=60) as resp:
        return json.loads(resp.read())


@unittest.skipUnless(is_xpu(), "intel_xpu DSA DCP is XPU-only")
@unittest.skipUnless(
    _visible_xpus() >= 4,
    "Holds a dcp=1 and a dcp=2 server at once, each tp=2, so it needs 4 XPUs.",
)
class TestGlmMoeDsaDcpParityXPU(CustomTestCase):
    model = MODEL_PATH
    non_dcp_url = "http://127.0.0.1:31601"
    dcp_url = "http://127.0.0.1:31602"

    @classmethod
    def setUpClass(cls):
        cls.non_dcp_process = popen_launch_server(
            cls.model,
            cls.non_dcp_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH * 3,
            other_args=_BASE_ARGS + ["--dcp-size", "1"],
        )
        cls.dcp_process = popen_launch_server(
            cls.model,
            cls.dcp_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH * 3,
            other_args=_BASE_ARGS
            + ["--dcp-size", str(DCP_SIZE), "--base-gpu-id", str(TP_SIZE)],
        )

    @classmethod
    def tearDownClass(cls):
        for name in ("non_dcp_process", "dcp_process"):
            if hasattr(cls, name):
                terminate_and_kill_process_tree(getattr(cls, name))

    def test_dsa_backends_resolved(self):
        info = _server_info(self.dcp_url)
        self.assertEqual(info["dcp_size"], DCP_SIZE)
        self.assertEqual(info["attention_backend"], "dsa")
        self.assertEqual(info["dsa_prefill_backend"], "intel_xpu")
        self.assertEqual(info["dsa_decode_backend"], "intel_xpu")

    def test_logprob_parity(self):
        for prompt in _PROMPTS:
            with self.subTest(prompt=prompt[:40]):
                base = _generate(self.non_dcp_url, prompt, 8)
                dcp = _generate(self.dcp_url, prompt, 8)
                self.assertTrue(dcp["ids"], "the DCP server produced no tokens")
                self.assertTrue(
                    all(lp is not None and math.isfinite(lp) for lp in dcp["logprobs"]),
                    f"non-finite logprob: {dcp['logprobs']}",
                )
                limit = len(base["ids"])
                for i, (x, y) in enumerate(zip(base["ids"], dcp["ids"])):
                    if x != y:
                        limit = i
                        break
                self.assertTrue(limit, "first token diverged, nothing was compared")
                for i, (x, y) in enumerate(
                    zip(base["logprobs"][:limit], dcp["logprobs"][:limit])
                ):
                    self.assertAlmostEqual(x, y, delta=_LOGPROB_TOL, msg=f"token {i}")


if __name__ == "__main__":
    unittest.main()
