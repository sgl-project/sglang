"""Check bitwise batch invariance for NPU RL rollouts.

Install both dependencies using the sgl-kernel-npu guide:
https://github.com/sgl-project/sgl-kernel-npu/blob/main/docs/api/en/operators/batch_invariant/installation.md

1. Run the matching CANN vendor `.run` installer with `--quiet`.
2. Unzip the Torch extension and run `bash build_and_install.sh` from its
   `batch_invariant_ops` directory in the test's Python environment.
3. Source the CANN environment and prepend the vendor's `op_api/lib` directory
   to `LD_LIBRARY_PATH`.

With Qwen3-0.6B in the Ascend model cache, run:
    ASCEND_RT_VISIBLE_DEVICES=0 python test/manual/ascend/test_npu_deterministic_inference.py -v
"""

import os
import unittest

from sglang.test.ascend.test_ascend_utils import QWEN3_0_6B_WEIGHTS_PATH
from sglang.test.ascend.test_npu_rl_utils import (
    flush_cache,
    get,
    npu_rl_env,
    npu_server,
    post,
)
from sglang.test.test_utils import CustomTestCase

MAX_NEW_TOKENS = 8
PROMPTS = (
    "The capital of France is",
    "1 + 1 =",
    "def hello():\n    return",
    "In a shocking finding, scientists discovered a herd of unicorns living in",
)
SAMPLING = {
    "temperature": 0,
    "max_new_tokens": MAX_NEW_TOKENS,
    "ignore_eos": True,
}

DETERMINISTIC_ARGS = (
    "--trust-remote-code",
    "--attention-backend",
    "ascend",
    "--mem-fraction-static",
    "0.5",
    "--context-length",
    "1024",
    "--enable-deterministic-inference",
)

HAVE_MODEL = os.path.isfile(os.path.join(QWEN3_0_6B_WEIGHTS_PATH, "config.json"))


def _require_batch_invariant_ops():
    import torch
    from sgl_kernel_npu.operators.batch_invariant import matmul_batch_invariant

    # The wrapper resolves the CANN vendor operator on the first call.
    matrix = torch.zeros((16, 16), device="npu", dtype=torch.float16)
    try:
        matmul_batch_invariant(matrix, matrix)
        torch.npu.synchronize()
    except ModuleNotFoundError as exc:
        if exc.name not in {"batch_invariant_ops", "batch_invariant_ops_lib"}:
            raise
        raise unittest.SkipTest(
            "batch_invariant_ops Torch extension is unavailable"
        ) from exc
    except RuntimeError as exc:
        if "aclnnMatmulBatchInvariantGetWorkspaceSize not in" not in str(exc):
            raise
        raise unittest.SkipTest(
            "CANN vendor op aclnnMatmulBatchInvariant is unavailable; "
            "install the matching batch-invariant CANN vendor package"
        ) from exc


def _signature_of(body):
    meta = body.get("meta_info", {})
    logprobs = tuple(item[0] for item in (meta.get("output_token_logprobs") or ()))
    if not logprobs:
        raise AssertionError("no output_token_logprobs returned")
    return (tuple(body["output_ids"]), logprobs)


def _request_signatures(base_url, prompts):
    body = post(
        base_url,
        "/generate",
        {
            "text": list(prompts),
            "sampling_params": dict(SAMPLING),
            "return_logprob": True,
        },
        timeout=300,
    ).json()
    if isinstance(body, list):
        return [_signature_of(item) for item in body]
    return [_signature_of(item) for item in body.get("data", [body])]


def _collect_trials(base_url):
    flush_cache(base_url)
    bs1 = [_request_signatures(base_url, [prompt])[0] for prompt in PROMPTS]

    flush_cache(base_url)
    bsn = _request_signatures(base_url, PROMPTS)

    flush_cache(base_url)
    shuffled = list(reversed(PROMPTS))
    reversed_results = _request_signatures(base_url, shuffled)
    bsn_reversed = [None] * len(shuffled)
    for position, prompt in enumerate(shuffled):
        bsn_reversed[PROMPTS.index(prompt)] = reversed_results[position]

    return {"bs1": bs1, "bsn": bsn, "bsn_reversed": bsn_reversed}


def _assert_bitwise_determinism(testcase, trials, label):
    for trial_name, signatures in trials.items():
        for index, signature in enumerate(signatures):
            testcase.assertEqual(
                signature,
                trials["bs1"][index],
                f"{label}: {trial_name} diverged from bs1 for prompt {index}\n"
                f"  bs1:     {trials['bs1'][index]}\n"
                f"  {trial_name}: {signature}",
            )


class _DeterministicServerCase:
    extra_server_args = ()

    @classmethod
    def setUpClass(cls):
        _require_batch_invariant_ops()
        env = npu_rl_env()
        cls._server = npu_server(
            QWEN3_0_6B_WEIGHTS_PATH,
            extra_args=(*DETERMINISTIC_ARGS, *cls.extra_server_args),
            env=env,
        )
        cls.base_url = cls._server.__enter__()
        cls.trials = _collect_trials(cls.base_url)

    @classmethod
    def tearDownClass(cls):
        cls._server.__exit__(None, None, None)


@unittest.skipUnless(HAVE_MODEL, f"model not found: {QWEN3_0_6B_WEIGHTS_PATH}")
class TestNpuDeterministicInference(_DeterministicServerCase, CustomTestCase):
    def test_01_bs1_matches_bsn_bitwise(self):
        _assert_bitwise_determinism(self, self.trials, "deterministic inference")


@unittest.skipUnless(HAVE_MODEL, f"model not found: {QWEN3_0_6B_WEIGHTS_PATH}")
class TestNpuDeterministicInferenceOnPolicyTarget(
    _DeterministicServerCase, CustomTestCase
):
    extra_server_args = ("--rl-on-policy-target", "fsdp")

    def test_01_bs1_matches_bsn_bitwise(self):
        _assert_bitwise_determinism(self, self.trials, "rl_on_policy_target=fsdp")

    def test_02_server_registered_the_target(self):
        try:
            info = get(self.base_url, "/server_info").json()
        except RuntimeError:
            # Older builds expose the same payload under /get_server_info.
            info = get(self.base_url, "/get_server_info").json()
        args = info.get("server_args", info)
        self.assertEqual(
            args.get("rl_on_policy_target"),
            "fsdp",
            "server did not register --rl-on-policy-target fsdp",
        )


if __name__ == "__main__":
    unittest.main()
