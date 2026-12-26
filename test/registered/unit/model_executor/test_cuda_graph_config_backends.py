"""Validate CUDA graph backend flag resolution and explicit precedence."""

import logging
import sys

import msgspec
import pytest

from sglang.srt.arg_groups.cuda_graph_hook import parse_cuda_graph_config
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _parse_graph_flags(**fields):
    sa = ServerArgs(model_path="dummy")
    for name, value in fields.items():
        msgspec.Struct.__setattr__(sa, name, value)
    parse_cuda_graph_config(sa)
    return resolution_result(sa, "cuda_graph_config")


def test_disable_flags_and_explicit_backend_precedence(caplog):
    for fields, phase, exp, warn_substr in (
        ({"disable_prefill_cuda_graph": True}, "prefill", Backend.DISABLED, None),
        (
            {
                "disable_prefill_cuda_graph": True,
                "cuda_graph_backend_prefill": Backend.BREAKABLE,
            },
            "prefill",
            Backend.BREAKABLE,
            "--cuda-graph-backend-prefill=breakable",
        ),
        (
            {
                "disable_decode_cuda_graph": True,
                "cuda_graph_backend_decode": Backend.FULL,
                "cuda_graph_config": {"decode": {"backend": Backend.DISABLED}},
            },
            "decode",
            Backend.DISABLED,
            None,
        ),
        (
            {
                "disable_decode_cuda_graph": True,
                "cuda_graph_config": {"decode": {"backend": Backend.FULL}},
            },
            "decode",
            Backend.FULL,
            "--cuda-graph-config decode.backend=full",
        ),
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            cfg = _parse_graph_flags(**fields)
        assert getattr(cfg, phase).backend == exp
        if warn_substr is None:
            assert not caplog.records
        else:
            assert any(warn_substr in r.getMessage() for r in caplog.records)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
