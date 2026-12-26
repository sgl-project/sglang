from __future__ import annotations

import uuid
from typing import ClassVar, Literal, Optional

from sglang.srt.environ import envs
from sglang.srt.kv_canary.config import CanaryMode
from sglang.test.kv_canary.mode_config import _MODE_CONFIGS, _ModeConfig
from sglang.test.kv_canary.utils import build_canary_server_args, post_parallel_generate
from sglang.test.kv_canary.violation_assert_mixin import CanaryViolationAssertMixin
from sglang.test.kv_canary.violation_log_utils import token_counts_by_runner
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)

_SHORT_PROMPT_BODY = ("The quick brown fox jumps over the lazy dog. " * 8).strip()


class CanaryPDFixture(CanaryViolationAssertMixin, PDDisaggregationServerBase):
    capture_per_side_logs = True

    model_mode: ClassVar[
        Literal["mha", "swa", "hybrid_linear", "mla_mock", "eagle_mock"]
    ]
    kv_canary_mode: ClassVar[CanaryMode] = CanaryMode.LOG
    # The servers warm up: a decode's warmup request arrives over a fake
    # transfer, and its rows must check clean.
    extra_server_args: ClassVar[tuple[str, ...]] = (
        "--kv-canary-real-data",
        "partial",
    )

    _cfg: ClassVar[Optional[_ModeConfig]] = None

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls._cfg = _MODE_CONFIGS[cls.model_mode]
        cls.model = cls._cfg.model_path

        canary_args = build_canary_server_args(
            kv_canary_mode=cls.kv_canary_mode,
            mode_cfg=cls._cfg,
            extra_server_args=cls.extra_server_args,
        )
        cls.extra_prefill_args = list(canary_args)
        cls.extra_decode_args = list(canary_args)
        # A short transfer may fit in one prefill forward.
        with envs.SGLANG_KV_CANARY_STATS_PRINT_EVERY_N_STEPS.override(1):
            cls.launch_all()

    def assert_clean_transfer(self, *, distinct_prompts: bool = False) -> list[dict]:
        counters = {"prefill": "write_tokens", "decode": "verify_tokens"}
        runners = (
            ("target", "draft") if self.model_mode == "eagle_mock" else ("target",)
        )

        def counts_by_rank(side: Literal["prefill", "decode"]):
            log = self._captured_log_text(side)
            size = self.prefill_tp_size if side == "prefill" else self.decode_tp_size
            # Single-rank servers omit the TP prefix.
            return [
                token_counts_by_runner(
                    log, counter=counters[side], tp_rank=rank if size > 1 else None
                )
                for rank in range(size)
            ]

        before = {side: counts_by_rank(side) for side in counters}
        results = self.send_parallel_short_requests(
            n=4, distinct_prompts=distinct_prompts
        )
        # Stats arrive one forward late. Flush the test batch even when all
        # prompts fit in one prefill, and exclude the pending warmup sample.
        self.send_parallel_short_requests(n=1, max_new_tokens=2, distinct_prompts=True)
        for side in counters:
            self.assert_no_violation(side=side)
            for rank, counts in enumerate(counts_by_rank(side)):
                for runner in runners:
                    start = len(before[side][rank].get(runner, ()))
                    samples = counts.get(runner, [])[start:]
                    self.assertTrue(
                        len(samples) >= 2 and samples[-1] > samples[0],
                        f"{side} TP{rank} {runner} {counters[side]} did not increase: {samples}",
                    )
        return results

    def send_parallel_short_requests(
        self,
        n: int,
        *,
        assert_all_success: bool = True,
        max_new_tokens: int = 100,
        timeout: float = 60.0,
        distinct_prompts: bool = False,
    ) -> list[dict]:
        if distinct_prompts:
            # Diverge at the very first token (request index before the per-call
            # nonce) so requests share no radix-dedupable prefix beyond a
            # tokenizer-added BOS, and retries never hit earlier attempts' cache.
            nonce = uuid.uuid4().hex[:8]
            prompts = [f"{i} {nonce} {_SHORT_PROMPT_BODY}" for i in range(n)]
        else:
            prompts = [_SHORT_PROMPT_BODY] * n
        results = post_parallel_generate(
            url=self.lb_url + "/generate",
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            timeout=timeout,
            # Greedy gemma-4-E2B-it, like a dummy-weight mock, can stop at its
            # first token, leaving D no decode forward to verify the KV on.
            ignore_eos=self.model_mode in ("swa", "mla_mock", "eagle_mock"),
        )
        if assert_all_success:
            for result in results:
                self.assertEqual(result.get("status_code"), 200, result)
        return results

    def _captured_log_text(
        self, side: Optional[Literal["prefill", "decode"]] = None
    ) -> str:
        if side == "prefill":
            stdout_buf = type(self)._prefill_stdout_buf
            stderr_buf = type(self)._prefill_stderr_buf
        elif side == "decode":
            stdout_buf = type(self)._decode_stdout_buf
            stderr_buf = type(self)._decode_stderr_buf
        else:
            raise ValueError(f"Unsupported side={side!r}")
        stdout_text = stdout_buf.getvalue() if stdout_buf is not None else ""
        stderr_text = stderr_buf.getvalue() if stderr_buf is not None else ""
        return stdout_text + stderr_text
