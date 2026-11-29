"""MI35x Qwen3.8-27B EAGLE-4 GSM8K accuracy + accept-length test (1-GPU)

EAGLE-4 runs in SGLang as an out-of-tree speculative algorithm: the
``eagle-harness`` package (https://github.com/eagle-hq/EAGLE-4) registers
``EAGLE_HARNESS`` through the ``sglang.srt.plugins`` entry point and drives the
engine through the plugin hooks of ``CustomSpecAlgo``: one target-verify graph
per verify width (``DecodeGraphVariants``) and its own GDN tree-verify kernels
(``LinearAttnVerifyExtension``), with the tree verify attention on the split-KV
kernel. This is the end-to-end gate of that path: the full GSM8K test split
(1319 lines: 5 shots, 1314 questions) through the completion API. Greedy
speculation must leave the accuracy where the target has it, and the draft tree
must be accepted at its usual length. Measured on one MI355X:

                                   no speculation      EAGLE-4       accept length
    upstream defaults                  0.953        0.951 - 0.957     7.65 - 7.73
    SGLANG_ROCM_GDN_ONLINE_MXFP4=0     0.961        0.960 - 0.961     7.58 - 7.60

(the first row quantizes the GDN projections online, which is the default on
gfx95x; the second serves them in bf16).

The launch is the MI355X recipe of the EAGLE-4 documentation
(docs/quickstart-amd.md): bf16, TP1, AITER target attention, eight running
requests, a 12-step top-4 tree of at most 32 verify tokens, and
``"mode": "serve"``, where a cost model sizes the tree of every round. In that
mode each batch size first measures speculation against plain decode, and the
requests it measures plain decode on never speculate again, so one short pass
settles the choice before the measured one; ``/flush_cache`` then resets the
accept-length statistics. ``cost_cache`` points at a fresh directory: the
choice is otherwise kept across starts under ``~/.cache/eagle-harness``.

Not part of a CI suite: the plugin is not in the AMD image, and it comes under
the Eagle 4 Source-Available License. To run it, install ``eagle-harness`` (or
put its checkout on PYTHONPATH) and point EAGLE4_TARGET_MODEL and
EAGLE4_DRAFT_MODEL at the checkpoints.

Registry: nightly-test-1-gpu-amd-mi35x-qwen38-27b-eagle4 suite (disabled)
"""

import importlib.util
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace

from huggingface_hub import snapshot_download

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.run_eval import run_eval
from sglang.test.test_utils import (
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_amd_ci(
    est_time=900,
    suite="nightly-test-1-gpu-amd-mi35x-qwen38-27b-eagle4",
    nightly=True,
    disabled="Needs the out-of-tree eagle-harness plugin, which the AMD image does not carry",
)

TARGET_MODEL = os.environ.get("EAGLE4_TARGET_MODEL", "Qwen/Qwen3.8-27B")
DRAFT_MODEL = os.environ.get("EAGLE4_DRAFT_MODEL", "EAGLE-Corp/Qwen3.8-27B-EAGLE4")
SERVER_LAUNCH_TIMEOUT = 1800
# Requests of the pass that settles "speculate or decode plainly" at eight
# running requests: enough to keep the batch full through both measurements.
WARMUP_EXAMPLES = 64

SERVER_ARGS = [
    "--tp-size",
    "1",
    "--dtype",
    "bfloat16",
    "--trust-remote-code",
    "--attention-backend",
    "aiter",
    "--page-size",
    "1",
    "--disable-overlap-schedule",
    "--disable-radix-cache",
    "--disable-prefill-cuda-graph",
    "--disable-cuda-graph-padding",
    "--cuda-graph-backend-decode",
    "full",
    "--cuda-graph-bs-decode",
    *(str(bs) for bs in range(1, 9)),
    "--max-running-requests",
    "8",
    "--max-mamba-cache-size",
    "8",
    "--mamba-ssm-dtype",
    "bfloat16",
    "--mem-fraction-static",
    "0.90",
    "--context-length",
    "32768",
    "--chunked-prefill-size",
    "8192",
    "--max-total-tokens",
    "65536",
    "--speculative-algorithm",
    "EAGLE_HARNESS",
    "--speculative-draft-model-quantization",
    "unquant",
    "--speculative-draft-attention-backend",
    "triton",
    "--speculative-attention-mode",
    "prefill",
    "--speculative-num-steps",
    "12",
    "--speculative-eagle-topk",
    "4",
    "--speculative-num-draft-tokens",
    "32",
]
# The ROCm image sets it; a bare-pip host does not.
SERVER_ENV = {"SGLANG_USE_AITER": "1"}


def _local_checkpoint(model: str) -> str:
    """The plugin picks its packaged MI355X cost profile by the config.json of
    both checkpoints, which it only reads from a local directory."""
    return model if os.path.isdir(model) else snapshot_download(model)


@unittest.skipIf(
    importlib.util.find_spec("eagle_harness") is None,
    "the eagle-harness plugin (EAGLE-4) is not installed",
)
class TestQwen38Eagle4MI35x(GSM8KMixin, CustomTestCase):
    """Qwen3.8-27B with its EAGLE-4 draft: GSM8K accuracy and accept length."""

    gsm8k_num_examples = 1319
    # About a point under the lowest score in the table above.
    gsm8k_score_threshold = 0.94
    # Tokens per verify round at eight running requests: 7.6 to 7.7 measured.
    gsm8k_accept_length_thres = 6.5

    @classmethod
    def setUpClass(cls):
        cls.model = _local_checkpoint(TARGET_MODEL)
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.cost_cache = tempfile.mkdtemp(prefix="eagle4_costs_")
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=SERVER_LAUNCH_TIMEOUT,
            other_args=[
                *SERVER_ARGS,
                "--speculative-draft-model-path",
                _local_checkpoint(DRAFT_MODEL),
                "--speculative-algorithm-config",
                json.dumps({"mode": "serve", "cost_cache": cls.cost_cache}),
            ],
            env=SERVER_ENV,
        )
        run_eval(
            SimpleNamespace(
                base_url=cls.base_url,
                model=cls.model,
                eval_name="gsm8k",
                num_examples=WARMUP_EXAMPLES,
                num_threads=cls.gsm8k_num_threads,
                api="completion",
                max_tokens=512,
                num_shots=cls.gsm8k_num_shots,
            )
        )

    @classmethod
    def tearDownClass(cls):
        try:
            kill_process_tree(cls.process.pid)
        finally:
            shutil.rmtree(cls.cost_cache, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
