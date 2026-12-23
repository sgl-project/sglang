"""Validate backend retirement without importing accelerator backends."""

import logging
import sys
from unittest.mock import patch

import msgspec
import pytest

from sglang.srt.arg_groups.cuda_graph_hook import parse_cuda_graph_config
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    default_prefill_backend,
    parse_cuda_graph_config_arg,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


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


def _parse_graph_flags(**fields):
    sa = ServerArgs(model_path="dummy")
    for name, value in fields.items():
        msgspec.Struct.__setattr__(sa, name, value)
    parse_cuda_graph_config(sa)
    return resolution_result(sa, "cuda_graph_config")


def test_disable_prefill_cuda_graph_sets_disabled_without_warning(caplog):
    """--disable-prefill-cuda-graph disables prefill capture cleanly when uncontested."""
    with caplog.at_level(logging.WARNING):
        cfg = _parse_graph_flags(disable_prefill_cuda_graph=True)
    assert cfg.prefill.backend == Backend.DISABLED
    assert not caplog.records


def test_explicit_backend_overrides_disable_flag_with_warning(caplog):
    """Explicit --cuda-graph-backend-* takes precedence over --disable-*-cuda-graph and warns."""
    with caplog.at_level(logging.WARNING):
        cfg = _parse_graph_flags(
            disable_prefill_cuda_graph=True,
            cuda_graph_backend_prefill=Backend.BREAKABLE,
        )
    assert cfg.prefill.backend == Backend.BREAKABLE
    assert any(
        "--cuda-graph-backend-prefill=breakable overrides --disable-prefill-cuda-graph"
        in record.getMessage()
        for record in caplog.records
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        cfg = _parse_graph_flags(
            disable_prefill_cuda_graph=True,
            cuda_graph_backend_prefill=Backend.DISABLED,
        )
    assert cfg.prefill.backend == Backend.DISABLED
    assert not caplog.records

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        cfg = _parse_graph_flags(
            disable_decode_cuda_graph=True,
            cuda_graph_backend_decode=Backend.FULL,
        )
    assert cfg.decode.backend == Backend.FULL
    assert any(
        "--cuda-graph-backend-decode=full overrides --disable-decode-cuda-graph"
        in record.getMessage()
        for record in caplog.records
    )

    # Explicit JSON backend="disabled" wins over convenience flag and suppresses warning.
    for phase, disable_field, backend_field, enabled_backend in (
        (
            "prefill",
            "disable_prefill_cuda_graph",
            "cuda_graph_backend_prefill",
            Backend.BREAKABLE,
        ),
        (
            "decode",
            "disable_decode_cuda_graph",
            "cuda_graph_backend_decode",
            Backend.FULL,
        ),
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            cfg = _parse_graph_flags(
                **{
                    disable_field: True,
                    backend_field: enabled_backend,
                    "cuda_graph_config": {phase: {"backend": Backend.DISABLED}},
                }
            )
        assert getattr(cfg, phase).backend == Backend.DISABLED
        assert not caplog.records

        # Explicit JSON enabled backend warns as a JSON override, not convenience flag.
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            cfg = _parse_graph_flags(
                **{
                    disable_field: True,
                    "cuda_graph_config": {phase: {"backend": enabled_backend}},
                }
            )
        assert getattr(cfg, phase).backend == enabled_backend
        assert any(
            f"--cuda-graph-config {phase}.backend={enabled_backend} overrides --disable-{phase}-cuda-graph"
            in record.getMessage()
            for record in caplog.records
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
