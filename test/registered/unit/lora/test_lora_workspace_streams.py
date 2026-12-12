from itertools import cycle
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.lora.workspace import LoraWorkspace
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="weekly", runner_config="cpu")


def test_nested_side_stream_skips_outer_pair_and_handles_pool_exhaustion(monkeypatch):
    workspace = LoraWorkspace()
    device = torch.device("cuda:0")
    caller = 1
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(workspace, "_caller", lambda _: caller)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda _: SimpleNamespace(cuda_stream=caller)
    )
    pool = cycle((1, 2, 1, 2, 3))
    monkeypatch.setattr(
        torch.cuda, "Stream", lambda *, device: SimpleNamespace(cuda_stream=next(pool))
    )

    caller = workspace.side_stream("cuda").cuda_stream
    assert caller == 2
    caller = workspace.side_stream(device).cuda_stream
    assert caller == 3
    # All candidate handles now belong to this workspace. Run on the caller.
    assert workspace.side_stream(device).cuda_stream == caller
    for compute_first in (False, True):
        work = []
        seen = workspace.run_parallel(
            name="test",
            device=device,
            compute=work.copy,
            side=lambda: work.append("side"),
            compute_first=compute_first,
        )
        assert work == ["side"]
        assert seen == ([] if compute_first else ["side"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
