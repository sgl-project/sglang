"""Unit tests for PD decode routed-experts collection boundaries."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.state_capturer.base import BaseTopkCapturer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _StubCapturer:
    """Minimal host-cache capturer backed by BaseTopkCapturer.get_topk."""

    def __init__(self, host_buffer: torch.Tensor):
        self.has_host_cache = True
        self.host_cache = SimpleNamespace(buffer=host_buffer)

    def get_topk(self, req_pool_idx, seqlen, req_to_token_pool, start_len=0):
        return BaseTopkCapturer.get_topk(
            self,
            req_pool_idx=req_pool_idx,
            seqlen=seqlen,
            req_to_token_pool=req_to_token_pool,
            start_len=start_len,
        )


def _make_processor(req_to_token: torch.Tensor):
    proc = object.__new__(SchedulerBatchResultProcessor)
    object.__setattr__(
        proc, "req_to_token_pool", SimpleNamespace(req_to_token=req_to_token)
    )
    return proc


def _make_req(
    prompt_ids: list[int],
    output_ids: list[int],
    *,
    return_routed_experts: bool = True,
    routed_experts_start_len: int = 0,
    req_pool_idx: int = 0,
) -> Req:
    req = Req(
        rid="req-0",
        origin_input_text="",
        origin_input_ids=prompt_ids,
        sampling_params=SamplingParams(),
        return_routed_experts=return_routed_experts,
        routed_experts_start_len=routed_experts_start_len,
    )
    req.output_ids = list(output_ids)
    req.kv.req_pool_idx = req_pool_idx
    return req


class TestPDDecodeRoutedExperts(CustomTestCase):
    def test_decode_collects_only_decode_rows_and_concat_matches_non_pd(self):
        """Decode used to gather its prompt slots too, so prefill + decode carried
        `prompt_len - start_len` zero or stale rows that looked like real experts."""
        prompt_len = 5
        output_len = 4
        seqlen = prompt_len + output_len
        num_layers, topk = 2, 2

        # Ground-truth routing for all tokens [0, seqlen - 1).
        truth = torch.arange(
            1, (seqlen - 1) * num_layers * topk + 1, dtype=torch.int32
        ).reshape(seqlen - 1, num_layers, topk)
        req_to_token = torch.arange(seqlen, dtype=torch.int32).unsqueeze(0)

        # Prefill host cache only wrote prompt tokens [0, prompt_len).
        prefill_host = torch.zeros((seqlen, num_layers, topk), dtype=torch.int32)
        prefill_host[:prompt_len] = truth[:prompt_len]

        # Decode host cache never ran prompt tokens (stale/zero in [0, prompt_len)),
        # and only wrote decode tokens [prompt_len, seqlen - 1).
        decode_host = torch.zeros((seqlen, num_layers, topk), dtype=torch.int32)
        decode_host[:prompt_len] = 999  # stale sentinel from prior evicted reqs
        decode_host[prompt_len : seqlen - 1] = truth[prompt_len : seqlen - 1]

        for start_len in (0, 2, prompt_len):
            with self.subTest(start_len=start_len):
                p_req = _make_req(
                    list(range(prompt_len)),
                    [100],
                    routed_experts_start_len=start_len,
                )
                d_req = _make_req(
                    list(range(prompt_len)),
                    [100, 101, 102, 103],
                    routed_experts_start_len=start_len,
                )

                p_proc = _make_processor(req_to_token)
                d_proc = _make_processor(req_to_token)

                with (
                    patch(
                        "sglang.srt.managers.scheduler_components.batch_result_processor.current_disaggregation_mode",
                        return_value=DisaggregationMode.PREFILL,
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_components.batch_result_processor.get_global_experts_capturer",
                        return_value=_StubCapturer(prefill_host),
                    ),
                ):
                    p_proc._maybe_collect_routed_experts(p_req)

                with (
                    patch(
                        "sglang.srt.managers.scheduler_components.batch_result_processor.current_disaggregation_mode",
                        return_value=DisaggregationMode.DECODE,
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_components.batch_result_processor.get_global_experts_capturer",
                        return_value=_StubCapturer(decode_host),
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_components.batch_result_processor.logger.warning"
                    ) as warn_mock,
                ):
                    d_proc._maybe_collect_routed_experts(d_req)
                    warn_mock.assert_not_called()

                self.assertEqual(p_req.routed_experts.shape[0], prompt_len - start_len)
                self.assertEqual(d_req.routed_experts.shape[0], output_len - 1)
                merged = torch.from_numpy(
                    np.concatenate([p_req.routed_experts, d_req.routed_experts])
                )
                torch.testing.assert_close(merged, truth[start_len : seqlen - 1])

    def test_decode_single_output_token_returns_empty_rows_without_warning(self):
        """A one-token decode owns no rows; it used to return the whole prompt
        from its stale host cache and the row-count check could not tell."""
        prompt_len = 6
        req_to_token = torch.arange(prompt_len + 1, dtype=torch.int32).unsqueeze(0)
        decode_host = torch.full((prompt_len + 1, 2, 2), 77, dtype=torch.int32)
        d_req = _make_req(list(range(prompt_len)), [200], routed_experts_start_len=0)
        d_proc = _make_processor(req_to_token)

        with (
            patch(
                "sglang.srt.managers.scheduler_components.batch_result_processor.current_disaggregation_mode",
                return_value=DisaggregationMode.DECODE,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.batch_result_processor.get_global_experts_capturer",
                return_value=_StubCapturer(decode_host),
            ),
            patch(
                "sglang.srt.managers.scheduler_components.batch_result_processor.logger.warning"
            ) as warn_mock,
        ):
            d_proc._maybe_collect_routed_experts(d_req)
            warn_mock.assert_not_called()

        self.assertEqual(d_req.routed_experts.shape, (0, 2, 2))


if __name__ == "__main__":
    unittest.main()
