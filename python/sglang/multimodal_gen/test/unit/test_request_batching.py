import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.multimodal_gen.configs.pipeline_configs.flux import FluxPipelineConfig
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.disaggregation.orchestrator import DiffusionServer
from sglang.multimodal_gen.runtime.managers.dynamic_batch_admission import (
    BatchAdmissionController,
)
from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req


@pytest.mark.parametrize("disaggregated_ar", [False, True])
@pytest.mark.parametrize(
    "mode,cap,dispatches",
    [
        ("dynamic", 1, [["a"], ["b"], ["c"], ["d"]]),
        ("opt-in", 1, [["a"], ["b"], ["c"], ["d"]]),
        ("dynamic", 2, [["a", "b"], ["c"], []]),  # d still waits for a partner
        ("opt-in", 2, [["a", "d"], ["b"], ["c"]]),
    ],
)
def test_mixed_queue_respects_request_and_server_policy(
    disaggregated_ar, mode, cap, dispatches
):
    args = SimpleNamespace(
        pipeline_config=FluxPipelineConfig(),
        model_path="flux",
        batching_mode=mode,
        batching_max_size=cap,
        batching_config=None,
        batching_delay_ms=60000,
        tp_size=1,
        has_layerwise_offload_components=lambda: False,
    )
    requests = [
        Req(request_id=key, sampling_params=SamplingParams(prompt=key, **options))
        for key, options in [
            ("a", {"allow_dynamic_batching": True}),
            ("b", {}),
            ("c", {"allow_dynamic_batching": False}),
            ("d", {"allow_dynamic_batching": True}),
        ]
    ]
    now = time.monotonic()
    if disaggregated_ar:
        server = object.__new__(DiffusionServer)
        server._tracker = Mock()
        state = server._glm_distributed_state = SimpleNamespace(
            server_args=args,
            active_ar_batch=None,
            ar_stage=Mock(),
            executor=Mock(),
            pending_ar_requests=[
                SimpleNamespace(
                    req=req, client_request_id=req.request_id, enqueue_time=now
                )
                for req in requests
            ],
        )

        def dispatch():
            state.active_ar_batch = None
            server._dispatch_glm_ar_batch_if_ready()
            if state.active_ar_batch is None:
                return []
            return [item.req.request_id for item in state.active_ar_batch[1]]

    else:
        scheduler = object.__new__(Scheduler)
        scheduler.server_args = args
        scheduler._batch_admission = BatchAdmissionController(args, gpu_id=0)
        scheduler._batch_metrics_enabled = False
        scheduler._batching_max_size = cap
        scheduler._batching_delay_s = 60
        scheduler.waiting_queue = deque((None, req, now) for req in requests)

        def dispatch():
            return [
                req.request_id for _, req in scheduler.get_next_batch_to_run() or []
            ]

    for expected in dispatches:
        assert dispatch() == expected


@pytest.mark.parametrize("driver_waits", [False, True])
def test_tp_batch_deadline_follows_driver(driver_waits):
    scheduler = object.__new__(Scheduler)
    scheduler.server_args = SimpleNamespace(
        pipeline_config=FluxPipelineConfig(), batching_mode="dynamic", tp_size=2
    )
    scheduler._batch_admission = SimpleNamespace(
        enabled=True,
        batch_is_full=lambda reqs: False,
        limit_reason_for_batch=lambda reqs: None,
        max_admissible_batch_size=lambda req: 4,
    )
    scheduler._batch_metrics_enabled = False
    scheduler._batching_max_size = 4
    scheduler._batching_delay_s = 1
    scheduler._broadcast_to_all_ranks = Mock(return_value=[driver_waits])
    req = Req(request_id="a", sampling_params=SamplingParams(prompt="a"))
    # Simulate a peer whose local timer is on the other side of the deadline.
    now = time.monotonic()
    scheduler.waiting_queue = deque([(None, req, now - 2 if driver_waits else now)])
    result = scheduler.get_next_batch_to_run()
    scheduler._broadcast_to_all_ranks.assert_called_once_with([not driver_waits])
    assert (result is None) == driver_waits
    assert bool(scheduler.waiting_queue) == driver_waits
