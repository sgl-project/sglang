"""Validate backend retirement without importing accelerator backends."""

import sys
from unittest.mock import patch

import pytest

from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    default_prefill_backend,
    parse_cuda_graph_config_arg,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


@pytest.mark.parametrize("backend", [Backend.FULL, Backend.BREAKABLE, Backend.DISABLED])
def test_supported_prefill_backends_round_trip(backend):
    raw = parse_cuda_graph_config_arg('{"prefill":{"backend":"' + backend + '"}}')
    config = CudaGraphConfig.from_dict(raw)
    assert config.prefill.backend == backend


@pytest.mark.parametrize(
    "cuda, expected", [(True, Backend.BREAKABLE), (False, Backend.DISABLED)]
)
def test_prefill_defaults_do_not_enable_unvalidated_platforms(cuda, expected):
    with patch("sglang.srt.utils.is_cuda", return_value=cuda):
        assert default_prefill_backend() == expected


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
