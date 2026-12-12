import unittest
from contextlib import ExitStack

import openai

from sglang.srt.environ import envs
from sglang.srt.utils import is_hip, kill_process_tree
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.kits.json_constrained_kit import JSONConstrainedMixin
from sglang.test.kits.matched_stop_kit import MatchedStopMixin
from sglang.test.kits.radix_cache_server_kit import run_radix_attention_test
from sglang.test.kits.sampling_penalty_kit import PenalizedEOSMixin
from sglang.test.kits.spec_server_kits import SpecGrammarKit, SpecLogprobKit
from sglang.test.test_utils import (
    DEFAULT_DRAFT_MODEL_DFLASH,
    DEFAULT_TARGET_MODEL_DFLASH,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=480, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=250, stage="extra-a", runner_config="1-gpu-small-amd")


class DFlashServerLaunchMixin:
    """DFlash server launch and config; each test class picks its contracts."""

    max_running_requests = 64
    attention_backend = "triton" if is_hip() else "flashinfer"
    page_size = 1
    other_launch_args = []
    # Base classes exercise the non-overlap (synchronous) scheduling path.
    disable_overlap = True
    overlap_plan_stream = False
    model = DEFAULT_TARGET_MODEL_DFLASH
    draft_model = DEFAULT_DRAFT_MODEL_DFLASH
    gsm8k_accuracy_thres = 0.75
    gsm8k_accept_length_thres = 2.8
    # (env, value) pairs applied around the server launch.
    extra_env_overrides: tuple = ()

    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        launch_args = [
            "--trust-remote-code",
            "--attention-backend",
            cls.attention_backend,
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            cls.draft_model,
            "--page-size",
            str(cls.page_size),
            "--max-running-requests",
            str(cls.max_running_requests),
            # Keep headroom for the draft KV pool + piecewise cuda graph
            # private pools on 32GB CI cards.
            "--mem-fraction-static",
            "0.7",
            "--cuda-graph-bs-decode",
            *[str(i) for i in range(1, cls.max_running_requests + 1)],
        ]
        if cls.disable_overlap:
            launch_args.append("--disable-overlap-schedule")
        launch_args.extend(cls.other_launch_args)
        with ExitStack() as stack:
            for env, value in (
                (envs.SGLANG_ENABLE_OVERLAP_PLAN_STREAM, cls.overlap_plan_stream),
                (envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY, 1),
                (envs.SGLANG_ENABLE_ASYNC_ASSERT, True),
                (envs.SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN, True),
                *cls.extra_env_overrides,
            ):
                stack.enter_context(env.override(value))
            cls.process = popen_launch_server(
                cls.model,
                cls.base_url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=launch_args,
            )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            kill_process_tree(cls.process.pid)


class DFlashServerContractsMixin(
    MatchedStopMixin,
    GSM8KMixin,
    JSONConstrainedMixin,
    PenalizedEOSMixin,
    SpecGrammarKit,
    SpecLogprobKit,
):
    """The full contract set."""

    def test_early_stop(self):
        client = openai.Client(base_url=self.base_url + "/v1", api_key="EMPTY")
        for i in range(8):
            max_tokens = (i % 3) + 1
            response = client.completions.create(
                model=self.model,
                prompt=f"There are {i} apples on the table. How to divide them equally?",
                max_tokens=max_tokens,
                temperature=0,
            )
            text = response.choices[0].text
            print(f"early_stop: max_tokens={max_tokens}, text={text!r}")
        assert self.process.poll() is None

    def test_eos_handling(self):
        client = openai.Client(base_url=self.base_url + "/v1", api_key="EMPTY")
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": "Today is a sunny day and I like"}],
            max_tokens=256,
            temperature=0.1,
        )
        text = response.choices[0].message.content
        print(f"eos_handling: text={text!r}")
        self.assertNotIn("<|eot_id|>", text)
        self.assertNotIn("<|end_of_text|>", text)
        assert self.process.poll() is None

    def test_greedy_determinism(self):
        client = openai.Client(base_url=self.base_url + "/v1", api_key="EMPTY")
        prompt = "The capital of France is"
        outputs = []
        for _ in range(2):
            response = client.completions.create(
                model=self.model,
                prompt=prompt,
                max_tokens=32,
                temperature=0,
            )
            outputs.append(response.choices[0].text)
        print(f"determinism: {outputs=}")
        self.assertEqual(outputs[0], outputs[1])
        assert self.process.poll() is None


class TestDFlashServerBase(
    DFlashServerLaunchMixin, CustomTestCase, DFlashServerContractsMixin
):
    """The default config: the only class in this file with the full contract set."""


class DFlashPage256RadixMixin:
    """Radix-attention smoke test for the page_size=256 configs."""

    def test_radix_attention(self):
        run_radix_attention_test(self.base_url, num_nodes=50)
        assert self.process.poll() is None


# The variants below run GSM8K plus the test of the knob they change.


class TestDFlashServerPage256OverlapHeadroom4(
    DFlashServerLaunchMixin, CustomTestCase, GSM8KMixin, DFlashPage256RadixMixin
):
    page_size = 256
    disable_overlap = False
    extra_env_overrides = ((envs.SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES, 4),)


class TestDFlashServerChunkedPrefill(
    DFlashServerLaunchMixin, CustomTestCase, GSM8KMixin
):
    other_launch_args = ["--chunked-prefill-size", "4"]


class TestDFlashServerOverlap(DFlashServerLaunchMixin, CustomTestCase, GSM8KMixin):
    disable_overlap = False

    def test_radix_attention(self):
        run_radix_attention_test(self.base_url)
        assert self.process.poll() is None


@unittest.skipIf(
    is_hip(),
    "borrowing is CUDA-only and ROCm has no DFLASH sampling-verify kernel",
)
class TestDFlashServerGraphPoolBorrow(
    DFlashServerLaunchMixin, CustomTestCase, GSM8KMixin
):
    """Verify probabilities served out of idle CUDA graph storage. Only the
    non-greedy accept path borrows, hence the sampled GSM8K below."""

    extra_env_overrides = (
        (envs.SGLANG_ENABLE_GRAPH_POOL_BORROW, 1),
        (envs.SGLANG_ENABLE_GRAPH_POOL_PRECARVE, 1),
    )
    disable_overlap = False
    gsm8k_temperature = 0.6
    gsm8k_top_p = 0.95
    # Measured over 4x200 examples per arm: score 0.7525 (sd 0.021) and accept
    # length 2.80, borrowing on or off. Corruption collapses accept length
    # toward 1.0; the accuracy floor is loose to absorb other hardware.
    gsm8k_accuracy_thres = 0.60
    gsm8k_accept_length_thres = 2.0


@unittest.skipIf(is_hip(), "the DFLASH round graphs are CUDA-only")
class TestDFlashServerRoundGraph(DFlashServerLaunchMixin, CustomTestCase, GSM8KMixin):
    """The accept (and, by default, the aux append) replayed from CUDA graphs. A
    graph replaying stale inputs collapses accept length toward 1.0; the sampled
    GSM8K takes the sampled accept, the branch with the most graph inputs."""

    extra_env_overrides = ((envs.SGLANG_OPT_DFLASH_ROUND_GRAPH, 1),)
    disable_overlap = False
    gsm8k_temperature = 0.6
    gsm8k_top_p = 0.95
    # The graphs replay the eager kernels, so the eager sampled thresholds hold.
    gsm8k_accuracy_thres = 0.60
    gsm8k_accept_length_thres = 2.0


if __name__ == "__main__":
    unittest.main()
