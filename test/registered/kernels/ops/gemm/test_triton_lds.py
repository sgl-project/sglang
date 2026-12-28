"""fit_num_stages sizes the pipeline to LDS the way Triton's AMD pipeliner fills it:
num_stages copies with async copy, num_stages - 1 when one stage goes through
registers. No GPU needed."""

import sys

import pytest
import torch
from triton.backends import backends

from sglang.kernels.ops.gemm import triton_lds
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=5, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    "amd" not in backends, reason="Triton was built without the AMD backend"
)

LDS_BYTES = {"gfx942": 64 * 1024, "gfx950": 160 * 1024}
KB = 1024
DEVICE = torch.device("cuda", 0)


@pytest.fixture
def arch(monkeypatch, request):
    monkeypatch.delenv("TRITON_HIP_USE_ASYNC_COPY", raising=False)
    monkeypatch.setattr(triton_lds, "_is_hip", True)
    monkeypatch.setattr(
        triton_lds,
        "lds_layout",
        lambda device: (LDS_BYTES[request.param], request.param),
    )
    return request.param


def test_is_a_noop_off_rocm(monkeypatch):
    monkeypatch.setattr(triton_lds, "_is_hip", False)
    assert triton_lds.fit_num_stages(4, 1 << 30, DEVICE) == 4


@pytest.mark.parametrize(
    "arch_name, expected",
    [("gfx90a", False), ("gfx942", False), ("gfx950", True), ("gfx1250", True)],
)
def test_async_copy_follows_the_triton_default(monkeypatch, arch_name, expected):
    monkeypatch.delenv("TRITON_HIP_USE_ASYNC_COPY", raising=False)
    assert triton_lds.is_async_copy_enabled(arch_name) is expected


@pytest.mark.parametrize("value, expected", [("1", True), ("0", False)])
@pytest.mark.parametrize("arch_name", ["gfx942", "gfx950"])
def test_async_copy_env_overrides_the_default(monkeypatch, arch_name, value, expected):
    monkeypatch.setenv("TRITON_HIP_USE_ASYNC_COPY", value)
    assert triton_lds.is_async_copy_enabled(arch_name) is expected


@pytest.mark.parametrize("arch", ["gfx942"], indirect=True)
def test_gfx942_async_copy_keeps_every_stage_in_lds(arch, monkeypatch):
    # Muse Spark's prefill router tile: 40 KB per stage.
    assert triton_lds.fit_num_stages(3, 40 * KB, DEVICE) == 2
    monkeypatch.setenv("TRITON_HIP_USE_ASYNC_COPY", "1")
    assert triton_lds.fit_num_stages(3, 40 * KB, DEVICE) == 1


@pytest.mark.parametrize("arch", ["gfx950"], indirect=True)
def test_gfx950_without_async_copy_fits_one_more_stage(arch, monkeypatch):
    assert triton_lds.fit_num_stages(3, 64 * KB, DEVICE) == 2
    monkeypatch.setenv("TRITON_HIP_USE_ASYNC_COPY", "0")
    assert triton_lds.fit_num_stages(3, 64 * KB, DEVICE) == 3


@pytest.mark.parametrize("arch", list(LDS_BYTES), indirect=True)
def test_one_stage_that_does_not_fit_raises(arch):
    limit = LDS_BYTES[arch]
    assert triton_lds.fit_num_stages(3, limit, DEVICE) == (2 if arch == "gfx942" else 1)
    with pytest.raises(ValueError, match="does not fit"):
        triton_lds.fit_num_stages(3, limit + 1, DEVICE)


def test_lds_layout_reads_bytes_and_bare_arch(monkeypatch):
    class Utils:
        @staticmethod
        def get_device_properties(device):
            assert device == 3
            return {"max_shared_mem": 65536, "arch": "gfx942:sramecc+:xnack-"}

    class Driver:
        class active:
            utils = Utils

    triton_lds.lds_layout.cache_clear()
    monkeypatch.setattr(triton_lds.triton.runtime, "driver", Driver)
    assert triton_lds.lds_layout(3) == (65536, "gfx942")
    triton_lds.lds_layout.cache_clear()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
