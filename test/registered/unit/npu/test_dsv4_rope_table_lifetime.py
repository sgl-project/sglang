import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TrackHalfTableClones(TorchDispatchMode):
    def __init__(self, shape):
        self.shape = shape
        self.references = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.clone.default and result.shape == self.shape:
            self.references.append(weakref.ref(result))
        return result


@pytest.mark.parametrize("use_buffer_owner", [False, True])
def test_interleaved_rope_keeps_only_finished_tables(use_buffer_owner):
    angles = torch.arange(24, dtype=torch.float32).reshape(8, 3) / 10
    freqs = torch.polar(torch.ones_like(angles), angles)
    owner = torch.nn.Module() if use_buffer_owner else None
    rope = Dsv4NpuRoPE(freqs, owner)
    probe = TrackHalfTableClones(freqs.shape)
    with probe:
        tables = rope.ensure_tables(torch.bfloat16)

    assert all(reference() is None for reference in probe.references)
    reused = rope.ensure_tables(torch.bfloat16, allow_build=False)
    assert all(a is b for a, b in zip(reused, tables, strict=True))

    positions = torch.tensor([7, 0, 3])
    cos, sin = rope.get_cos_sin(
        positions, torch.bfloat16, inverse=True, allow_build=False
    )
    expected = freqs.index_select(0, positions)
    torch.testing.assert_close(cos, expected.real.repeat_interleave(2, -1).bfloat16())
    torch.testing.assert_close(sin, -expected.imag.repeat_interleave(2, -1).bfloat16())
