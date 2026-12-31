"""CPU tests for DeepSeek V4.1 vision routing on Ascend."""

from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.hardware_backend.npu.dsv4 import vision
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=3, suite="extra-a-test-npu")


def test_npu_vision_routing_uses_the_moe_row_domain():
    batch = NS(
        forward_mode=ForwardMode.EXTEND,
        global_forward_mode=ForwardMode.EXTEND,
        mm_input_embeds=None,
    )
    # A remote image is visible only when we gather before routing.
    assert not vision.needs_vision_topk(batch, gather_dp_rows=False)
    assert vision.needs_vision_topk(batch, gather_dp_rows=True)
    batch.forward_mode = ForwardMode.IDLE
    assert vision.needs_vision_topk(batch, gather_dp_rows=True)
    batch.mm_input_embeds = torch.empty(1, 4)
    batch.forward_mode = ForwardMode.EXTEND
    assert vision.needs_vision_topk(batch, gather_dp_rows=False)
    for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
        batch.forward_mode = batch.global_forward_mode = mode
        for gather in (False, True):
            assert not vision.needs_vision_topk(batch, gather_dp_rows=gather)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
