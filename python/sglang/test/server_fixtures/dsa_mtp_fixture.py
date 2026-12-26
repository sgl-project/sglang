"""DSA model + MTP (EAGLE) speculative-decoding server fixture.

Variants combine `DsaMtpServerBase` (server lifecycle) with
`DsaMtpEvalConfigDefaults` (shared eval thresholds/params),
`GSM8KMixin` and `SpecDecodingMixin`, then set `model` and per-variant
overrides (`attn_dp_size`, `mem_fraction_static`, `bs_1_speed_thres`).

Example:
    class TestDsv32DP(
        DsaMtpServerBase,
        DsaMtpEvalConfigDefaults,
        GSM8KMixin,
        SpecDecodingMixin,
    ):
        model = "deepseek-ai/DeepSeek-V3.2"
        attn_dp_size = 8
        bs_1_speed_thres = 90

The base itself is NOT a runnable test (no `test_*` methods until a subclass
mixes in the kits), so unittest discovery picks it up as empty.
"""

from typing import Optional

from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
    terminate_and_kill_process_tree,
)


class DsaMtpEvalConfigDefaults:
    """Eval thresholds & params shared across DSA-MTP regression variants."""

    # GSM8KMixin defaults. `gsm8k_accuracy_thres` is measured on the FP8
    # variants; lower-scoring quantizations override it per variant.
    gsm8k_accuracy_thres = 0.925
    gsm8k_accept_length_thres = 3.7
    gsm8k_num_questions = 500
    gsm8k_num_threads = 500
    gsm8k_num_shots = 20

    # SpecDecodingMixin default; per-variant subclasses set `bs_1_speed_thres`.
    accept_length_thres = 4.0


class DsaMtpServerBase(CustomTestCase):
    base_url = DEFAULT_URL_FOR_TEST

    # Subclasses must set `model`; the others have sensible defaults.
    model: str = ""
    tp_size: int = 8
    attn_dp_size: int = 1
    mem_fraction_static: Optional[float] = None
    extra_server_args = ()

    # EAGLE MTP config (fixed across DSA-MTP variants).
    speculative_algorithm: str = "EAGLE"
    speculative_num_steps: int = 5
    speculative_eagle_topk: int = 1
    speculative_num_draft_tokens: int = 6

    @classmethod
    def get_server_args(cls):
        assert cls.model, f"{cls.__name__} must set `model`"
        args = ["--trust-remote-code", "--tp", str(cls.tp_size)]
        if cls.attn_dp_size > 1:
            args += ["--attn-dp-size", str(cls.attn_dp_size)]
        args += [
            "--speculative-algorithm",
            cls.speculative_algorithm,
            "--speculative-num-steps",
            str(cls.speculative_num_steps),
            "--speculative-eagle-topk",
            str(cls.speculative_eagle_topk),
            "--speculative-num-draft-tokens",
            str(cls.speculative_num_draft_tokens),
            "--model-loader-extra-config",
            '{"enable_multithread_load": true, "num_threads": 64}',
        ]
        if cls.mem_fraction_static is not None:
            args += ["--mem-frac", str(cls.mem_fraction_static)]
        args += list(cls.extra_server_args)
        return args

    @classmethod
    def setUpClass(cls):
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=cls.get_server_args(),
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "process") and cls.process:
            terminate_and_kill_process_tree(cls.process, wait_timeout=60)
