"""Generation steps without a host length mirror get their sums from a no-sync device copy."""

import sys
from types import SimpleNamespace

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from sglang.srt.model_executor import step_span_utils
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.observability.profile_utils import build_step_span_name
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=6, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=6, stage="extra-a", runner_config="1-gpu-small-amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _verify_batch(seq_lens, seq_lens_cpu=None):
    return SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=len(seq_lens),
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens_cpu,
        spec_info=SimpleNamespace(num_tokens_per_req=4),
        extend_num_tokens=None,
    )


def _profiled_names(run):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step_span_utils.set_detailed_annotations_enabled(True)
        labels = run()
        step_span_utils.set_detailed_annotations_enabled(False)
    return labels, sorted(
        {e.name for e in prof.events() if e.name.startswith("step_lens[")}
    )


def test_device_lengths_give_the_sums_a_host_mirror_would():
    seq_lens = torch.tensor([100, 200, 300], device="cuda", dtype=torch.int32)

    def run():
        first = build_step_span_name(_verify_batch(seq_lens), forward_id=7)
        # A later in-place update must not leak into the step already launched.
        seq_lens.add_(1)
        second = build_step_span_name(_verify_batch(seq_lens), forward_id=8)
        return first, second

    labels, lens = _profiled_names(run)
    mirrored = build_step_span_name(
        _verify_batch(seq_lens, seq_lens_cpu=torch.tensor([100, 200, 300])),
        detailed_annotations=True,
        forward_id=7,
    )
    assert labels == (
        "step[VERIFY bs=3 forward_id=7]",
        "step[VERIFY bs=3 forward_id=8]",
    )
    sums_7 = mirrored[len("step[VERIFY bs=3 ") : -len(" forward_id=7]")]
    assert lens[0] == f"step_lens[VERIFY bs=3 forward_id=7 {sums_7}]"
    assert lens[1] == (
        "step_lens[VERIFY bs=3 forward_id=8 g_sq=12 g_sqsq=48 g_sqsk=2412 g_sk=603]"
    )


def test_a_host_mirror_stages_nothing():
    batch = _verify_batch(
        torch.tensor([5, 6], device="cuda"), seq_lens_cpu=torch.tensor([5, 6])
    )
    _, lens = _profiled_names(lambda: build_step_span_name(batch, forward_id=1))
    assert lens == []


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
