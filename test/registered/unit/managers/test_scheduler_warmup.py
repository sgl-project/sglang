import sys
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import scheduler

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class CaptureReached(Exception):
    pass


@pytest.mark.parametrize("overlap", [False, True])
def test_scheduler_joins_after_weights_and_before_kv_sizing_and_capture(overlap):
    steps = Mock()
    steps.capture.side_effect = CaptureReached
    state = SimpleNamespace(
        init_tp_model_worker=steps.load,
        tp_worker=SimpleNamespace(start_startup_weight_load=steps.start_overlap),
        maybe_init_draft_worker=steps.load_draft,
        init_memory_pools=steps.allocate,
        enable_unified_memory=False,
        init_all_attention_backends=steps.attention,
        init_all_cuda_graphs=steps.capture,
    )
    with (
        patch.object(
            scheduler,
            "get_model",
            return_value=SimpleNamespace(is_startup_weight_load_overlap=overlap),
        ),
        patch.object(scheduler.warmup, "join", steps.join),
        pytest.raises(CaptureReached),
    ):
        scheduler.Scheduler.init_model_worker(state)

    expected = [call.load()]
    if overlap:
        expected.append(call.start_overlap())
    assert steps.mock_calls == expected + [
        call.load_draft(),
        call.join(),
        call.allocate(),
        call.attention(),
        call.capture(),
    ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
