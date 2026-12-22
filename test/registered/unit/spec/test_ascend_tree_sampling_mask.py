import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.logits_processor import SamplingMaskStatus
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
    UpdateRejected,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative import spec_sampling_mask
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_ascend_tree_sampling_mask_admission(monkeypatch):
    req = SimpleNamespace(sampling_params=SimpleNamespace(top_k=2, min_p=0.0))
    cfg = SimpleNamespace(
        enable_multi_layer_eagle=False,
        speculative_eagle_topk=1,
        speculative_use_rejection_sampling=False,
        speculative_accept_threshold_single=1.0,
        speculative_accept_threshold_acc=1.0,
    )
    monkeypatch.setattr(spec_sampling_mask, "get_spec", lambda: cfg)
    validate = spec_sampling_mask.validate_spec_sampling_mask_request
    eagle = SpeculativeAlgorithm.EAGLE3

    monkeypatch.setattr(spec_sampling_mask, "SUPPORTS_EXACT_NPU_TREE_ACCEPTANCE", False)
    assert validate(req, eagle)
    monkeypatch.setattr(spec_sampling_mask, "SUPPORTS_EXACT_NPU_TREE_ACCEPTANCE", True)
    assert validate(req, SpeculativeAlgorithm.NGRAM)
    assert validate(req, SpeculativeAlgorithm.FROZEN_KV_MTP)
    with spec_sampling_mask.envs.SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING.override(
        False
    ):
        assert validate(req, eagle) is None
        assert validate(req, SpeculativeAlgorithm.from_string("NEXTN")) is None
        cfg.enable_multi_layer_eagle = True
        cfg.speculative_eagle_topk = 2
        assert "chain drafting" in validate(req, eagle)
        cfg.speculative_eagle_topk = 1
        assert validate(req, eagle) is None
        cfg.speculative_use_rejection_sampling = True
        assert "target-only" in validate(req, eagle)


def test_ascend_tree_threshold_guard_tracks_live_mask_requests(monkeypatch):
    monkeypatch.setattr(spec_sampling_mask, "SUPPORTS_EXACT_NPU_TREE_ACCEPTANCE", True)
    req = SimpleNamespace(return_sampling_mask=True, finished=lambda: False)
    scheduler = SimpleNamespace(
        spec_algorithm=SpeculativeAlgorithm.EAGLE3,
        request_lists=lambda: {"running": [req]},
    )
    controller = SchedulerInternalStateController(scheduler, record_step_time=False)
    with get_context().override_server_args(enable_watermark=False):
        key = "speculative_accept_threshold_acc"
        with pytest.raises(UpdateRejected, match="Ascend EAGLE"):
            controller._validate_accept_threshold(key, 0.5)
        controller._validate_accept_threshold(key, 1.0)
        req.finished = lambda: True
        controller._validate_accept_threshold(key, 0.5)


def test_ascend_tree_sampling_mask_uses_committed_rows_and_detects_overflow():
    info = SimpleNamespace(
        sampling_mask_batch_indices=torch.tensor([0]),
        sampling_support_logprobs_capture_indices=torch.tensor([0]),
    )
    probs = torch.tensor([[[0.75, 0.25, 0], [1, 0, 0], [0.2, 0.3, 0.5]]])
    output = spec_sampling_mask.build_ascend_tree_sampling_mask(
        info,
        probs,
        torch.tensor([0, 0, 2]),
        torch.tensor([[0, 2, -1]]),
        torch.tensor([2]),
        max_tokens=2,
    )

    assert output.token_ids[0, :2].tolist() == [[0, 1], [2, 1]]
    assert output.statuses[0, :2].tolist() == [
        SamplingMaskStatus.OK,
        SamplingMaskStatus.OVERFLOW,
    ]
    torch.testing.assert_close(
        output.selected_logprobs[0, :2], torch.tensor([0.75, 0.5]).log()
    )


def test_tree_status_reaches_context_parallel_replicas():
    from sglang.srt.speculative.eagle_utils import sync_tree_sampling_mask_status

    parallel = SimpleNamespace(
        attn_tp_group=SimpleNamespace(world_size=1),
        attn_cp_size=2,
        attn_cp_group=SimpleNamespace(world_size=2, device_group="cp"),
    )
    statuses = torch.zeros((1, 2), dtype=torch.int8)
    with (
        patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
        patch(
            "sglang.srt.layers.dp_attention.is_dp_attention_enabled", return_value=True
        ),
        patch.object(torch.distributed, "all_reduce") as reduce,
    ):
        sync_tree_sampling_mask_status(statuses)
    reduce.assert_called_once_with(
        statuses, op=torch.distributed.ReduceOp.MAX, group="cp"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
