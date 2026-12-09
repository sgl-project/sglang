from types import SimpleNamespace

import torch

from sglang.kernels.ops.diffusion.layout import usp_relayout_jit
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="extra-test-cpu-intel")
register_cpu_ci(est_time=1, suite="extra-test-cpu-arm64")


def test_usp_relayout_jit_is_disabled_only_on_musa(monkeypatch):
    tensor = SimpleNamespace(
        is_cuda=True,
        dtype=torch.float16,
        numel=lambda: 16,
        is_contiguous=lambda: True,
    )

    monkeypatch.setattr(usp_relayout_jit.current_platform, "is_musa", lambda: True)
    assert not usp_relayout_jit.can_use_usp_merge_heads(tensor)

    monkeypatch.setattr(usp_relayout_jit.current_platform, "is_musa", lambda: False)
    assert usp_relayout_jit.can_use_usp_merge_heads(tensor)
