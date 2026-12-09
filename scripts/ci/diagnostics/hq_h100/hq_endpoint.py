"""Pytest-side observer: retain the measured native HTTP response, including on pass."""

import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def hq_endpoint(monkeypatch, request):
    from sglang.multimodal_gen.test.server.test_server_common import DiffusionServerBase

    case = "ltx_2_3_hq_pipeline"
    assert request.node.name == f"test_diffusion_generation[{case}]"
    original = DiffusionServerBase.run_and_collect

    def capture(self, ctx, case_id, generate_fn, collect_perf=True):
        assert case_id == case and collect_perf
        record, body = original(self, ctx, case_id, generate_fn, collect_perf)
        assert body[4:8] == b"ftyp" and len(body) > 32, "missing measured MP4"
        with Path(os.environ["HQ_ENDPOINT"]).open("xb") as f:
            f.write(body)
        return record, body

    monkeypatch.setattr(DiffusionServerBase, "run_and_collect", capture)
