# SPDX-License-Identifier: Apache-2.0
"""Unit tests for GPUWorker.release_memory_occupation dropping BCG."""

from unittest.mock import MagicMock

import pytest

from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker


def _make_worker(pipeline, controller):
    worker = GPUWorker.__new__(GPUWorker)
    worker.pipeline = pipeline
    worker.memory_occupation = controller
    return worker


def _make_pipeline():
    stage = MagicMock()
    pipeline = MagicMock()
    pipeline.stages = [stage]
    return pipeline, stage


def test_release_memory_occupation_drops_bcg_on_success():
    pipeline, stage = _make_pipeline()
    ctrl = MagicMock()
    ctrl.release_memory_occupation.return_value = {
        "success": True,
        "sleeping": True,
        "message": "released",
    }
    worker = _make_worker(pipeline, ctrl)

    res = worker.release_memory_occupation()

    assert res["success"] is True
    stage.drop_breakable_cuda_graphs.assert_called_once_with(
        "weights moved by release_memory_occupation"
    )


def test_release_memory_occupation_pipeline_none_no_crash():
    ctrl = MagicMock()
    ctrl.release_memory_occupation.return_value = {
        "success": False,
        "sleeping": False,
        "message": "pipeline not initialized",
    }
    worker = _make_worker(None, ctrl)

    res = worker.release_memory_occupation()

    assert res["success"] is False


def test_release_memory_occupation_failure_keeps_bcg():
    pipeline, stage = _make_pipeline()
    ctrl = MagicMock()
    ctrl.release_memory_occupation.return_value = {
        "success": False,
        "sleeping": False,
        "message": "simulated failure",
    }
    worker = _make_worker(pipeline, ctrl)

    res = worker.release_memory_occupation()

    assert res["success"] is False
    stage.drop_breakable_cuda_graphs.assert_not_called()


def test_release_memory_occupation_fsdp_error_keeps_bcg():
    pipeline, stage = _make_pipeline()
    ctrl = MagicMock()
    ctrl.release_memory_occupation.side_effect = RuntimeError(
        "sleep/wake does not support FSDP inference"
    )
    worker = _make_worker(pipeline, ctrl)

    with pytest.raises(RuntimeError, match="FSDP"):
        worker.release_memory_occupation()

    stage.drop_breakable_cuda_graphs.assert_not_called()


def test_release_memory_occupation_double_sleep_idempotent():
    pipeline, stage = _make_pipeline()
    ctrl = MagicMock()
    ctrl.release_memory_occupation.side_effect = [
        {"success": True, "sleeping": True, "message": "released"},
        {"success": True, "sleeping": True, "message": "already sleeping"},
    ]
    worker = _make_worker(pipeline, ctrl)

    r1 = worker.release_memory_occupation()
    r2 = worker.release_memory_occupation()

    assert r1["success"] is True and r2["success"] is True
    assert stage.drop_breakable_cuda_graphs.call_count == 2
