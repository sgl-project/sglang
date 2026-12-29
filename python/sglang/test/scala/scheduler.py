# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU fixture for decode selection with native and SCALA allocators."""

from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.decode_token_estimator import (
    DecodeTokenEstimator,
)


class DecodeScheduler(SchedulerDisaggregationDecodeMixin):
    """Run the upstream scheduler methods without binding any SCALA hooks."""

    update_running_batch = Scheduler.update_running_batch
    _try_update_running_batch = Scheduler._try_update_running_batch
    _resolve_decode_pressure = Scheduler._resolve_decode_pressure
    _finish_running_batch = Scheduler._finish_running_batch
    _reqs_finishing_inflight = Scheduler._reqs_finishing_inflight

    def __init__(self, allocator):
        self.forward_ct = 1
        self.enable_skip_finishing_decode = False
        self.uocr_runtime = None
        self.decode_offload_manager = None
        self.token_to_kv_pool_allocator = allocator
        self.tree_cache = SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(state_slots=None)
        )
        self.decode_token_estimator = DecodeTokenEstimator.fixed(1.0)
        self.metrics_reporter = SimpleNamespace(
            num_retracted_reqs=0, enable_metrics=False, record_retractions=Mock()
        )
        self.request_retirer = Mock()
        self._add_request_to_queue = Mock()
