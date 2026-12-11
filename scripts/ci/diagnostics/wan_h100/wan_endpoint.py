"""Observe the measured HTTP response on success and failure alike."""

import hashlib
import os
from pathlib import Path

import pytest

CASE = "wan2_1_i2v_14b_720P_2gpu"


@pytest.fixture(autouse=True)
def measured_response(monkeypatch, request):
    from sglang.multimodal_gen.test.server.test_server_common import DiffusionServerBase

    if request.node.name != f"test_diffusion_generation[{CASE}]":
        pytest.fail("wrong diagnostic case")
    original = DiffusionServerBase.run_and_collect

    def capture(self, ctx, case_id, generate_fn, collect_perf=True):
        record, content = original(self, ctx, case_id, generate_fn, collect_perf)
        if (
            case_id != CASE
            or not collect_perf
            or len(content) < 32
            or content[4:8] != b"ftyp"
        ):
            raise ValueError("expected one native measured MP4")
        dest = Path(os.environ["WAN_ROOT"]) / "arms" / os.environ["WAN_ARM"]
        with (dest / "response.mp4").open("xb") as f:
            f.write(content)
        with (dest / "response.sha256").open("x") as f:
            print(hashlib.sha256(content).hexdigest(), file=f)
        return record, content

    monkeypatch.setattr(DiffusionServerBase, "run_and_collect", capture)
