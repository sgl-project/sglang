import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.fla import fused_recurrent
from sglang.srt.utils import device
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


@pytest.fixture
def hip_devices(monkeypatch):
    arches = ("gfx950", "gfx942:sramecc+:xnack-", "gfx941", "gfx9420")
    monkeypatch.setattr(device, "is_hip", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(gcnArchName=arches[index]),
    )
    device.is_gfx942_supported.cache_clear()
    yield
    device.is_gfx942_supported.cache_clear()


def _policy(
    batch_size, index=1, qkv=torch.bfloat16, state=torch.float32, hvk=(12, 128, 128)
):
    return fused_recurrent._packed_decode_state_cache_modifiers(
        batch_size, torch.device("cuda", index), qkv, state, hvk
    )


@pytest.mark.parametrize(
    "batch_size, expected",
    [
        (1, ("", "")),
        (2, (".cg", "")),
        (48, (".cg", "")),
        (127, (".cg", "")),
        (128, (".cg", ".cs")),
        (179, (".cg", ".cs")),
        (256, (".cg", ".cs")),
    ],
)
def test_packed_decode_cache_boundaries(hip_devices, batch_size, expected):
    assert _policy(batch_size) == expected


def test_packed_decode_cache_scope(hip_devices, monkeypatch):
    assert _policy(128, index=0) == ("", "")
    assert _policy(128, index=1) == (".cg", ".cs")
    assert _policy(128, index=2) == ("", "")
    assert _policy(128, index=3) == ("", "")
    assert _policy(128, qkv=torch.float16) == ("", "")
    assert _policy(128, state=torch.bfloat16) == ("", "")
    for shape in ((8, 128, 128), (12, 64, 128), (12, 128, 64)):
        assert _policy(128, hvk=shape) == ("", "")

    monkeypatch.setattr(device, "is_hip", lambda: False)
    device.is_gfx942_supported.cache_clear()
    assert _policy(128) == ("", "")


@pytest.mark.parametrize("batch_size", [127, 128])
def test_packed_decode_graph_matches_single_rows(batch_size):
    if not device.is_hip() or not device.is_gfx942_supported(
        torch.cuda.current_device()
    ):
        pytest.skip("requires gfx942")

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        gen = torch.Generator(device="cuda").manual_seed(42)

        def rand(*shape, dtype=torch.bfloat16):
            return torch.randn(*shape, device="cuda", generator=gen, dtype=dtype)

        mixed = rand(batch_size, 2560)
        a, b = rand(batch_size, 12), rand(batch_size, 12)
        A_log, dt_bias = rand(12, dtype=torch.float32), rand(12)
        state = rand(batch_size + 3, 12, 128, 128, dtype=torch.float32)
        indices = torch.randperm(
            len(state), device="cuda", generator=gen, dtype=torch.int32
        )[:batch_size]
        indices[-1] = -1
        out = mixed.new_empty(batch_size, 1, 12, 128)

        def run(rows, pool, output):
            fused_recurrent.fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=mixed[rows],
                a=a[rows],
                b=b[rows],
                A_log=A_log,
                dt_bias=dt_bias,
                scale=128**-0.5,
                initial_state=pool,
                out=output[rows],
                ssm_state_indices=indices[rows],
                use_qk_l2norm_in_kernel=True,
            )

        run(slice(None), state, out)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run(slice(None), state, out)

        ref_state = state.clone()
        ref_out = torch.empty_like(out)
        for _ in range(2):
            graph.replay()
            for i in range(batch_size):
                run(slice(i, i + 1), ref_state, ref_out)
            assert torch.equal(out.view(torch.uint8), ref_out.view(torch.uint8))
            assert torch.equal(state.view(torch.uint8), ref_state.view(torch.uint8))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
