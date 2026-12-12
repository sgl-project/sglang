"""Qwen3-Next MTP with PD disaggregation: prefill and decode servers on the
unified memory pool keep the GSM8K accuracy and acceptance length of the pair on
the static pools. Both peers must use the same state layout to transfer
recurrent state, so each phase configures them alike. The decode side receives
the transferred state and verifies into request entries on the unified pool."""

import unittest

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.unified_parity_kit import UNIFIED_ARGS, UnifiedPoolParityMixin
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)
from sglang.test.test_utils import terminate_and_kill_process_tree

register_cuda_ci(est_time=1800, stage="weekly", runner_config="8-gpu-b200")

MTP_ARGS = [
    "--trust-remote-code",
    "--speculative-algorithm",
    "NEXTN",
    "--speculative-num-steps",
    "3",
    "--speculative-eagle-topk",
    "1",
    "--speculative-num-draft-tokens",
    "4",
    "--mem-fraction-static",
    "0.8",
]


class TestQwen3NextPDDecodeUnifiedParity(
    UnifiedPoolParityMixin, PDDisaggregationServerBase
):
    model = "Qwen/Qwen3-Next-80B-A3B-Instruct"
    prefill_tp_size = 4
    decode_tp_size = 4
    decode_base_gpu_id = 4

    def launch(self, unified):
        cls = type(self)
        args = MTP_ARGS + (UNIFIED_ARGS if unified else [])
        cls.extra_prefill_args = list(args)
        cls.extra_decode_args = list(args)
        cls.start_prefill()
        cls.start_decode()
        cls.wait_server_ready(cls.prefill_url + "/health", process=cls.process_prefill)
        cls.wait_server_ready(cls.decode_url + "/health", process=cls.process_decode)
        cls.launch_lb()

        def stop():
            kill_process_tree(cls.process_lb.pid, wait_timeout=60)
            for process in (cls.process_decode, cls.process_prefill):
                terminate_and_kill_process_tree(process, wait_timeout=60)
            cls.process_lb = cls.process_decode = cls.process_prefill = None

        return cls.lb_url, stop


if __name__ == "__main__":
    unittest.main()
