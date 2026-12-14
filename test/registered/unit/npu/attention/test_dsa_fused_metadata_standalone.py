"""Device-level replay check that can run without importing the SGLang package."""

import importlib.util
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("page,ratio", [(64, 2), (128, 4), (256, 8)])
@pytest.mark.parametrize("steps,batch", [(3, 1), (4, 8)])
def test_fused_metadata_runtime_layout(page, ratio, steps, batch):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    path = (
        Path(__file__).resolve().parents[5]
        / "python/sglang/srt/hardware_backend/npu/attention/dsa_draft_metadata.py"
    )
    spec = importlib.util.spec_from_file_location("dsa_draft_metadata_standalone", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    width = 12
    table = torch.arange((batch + 1) * width, dtype=torch.int32).reshape(
        batch + 1, width
    )
    table = (table.repeat_interleave(page, dim=1) * page).npu()
    slots = torch.arange(batch, 0, -1, dtype=torch.int64).npu()
    buffers = []
    for _ in range(steps):
        buffers.append(
            (
                torch.zeros(batch, dtype=torch.int32, device="npu"),
                torch.zeros(batch, dtype=torch.int32, device="npu"),
                torch.full((batch, width), -19, dtype=torch.int32, device="npu"),
                torch.full((batch, width), 28, dtype=torch.int32, device="npu"),
                torch.zeros(
                    (batch, (width + ratio - 1) // ratio),
                    dtype=torch.int32,
                    device="npu",
                ),
                torch.zeros(batch, dtype=torch.int64, device="npu"),
                torch.zeros(batch, dtype=torch.int64, device="npu"),
                torch.zeros(batch, dtype=torch.int64, device="npu"),
            )
        )
    pointers = [[t.data_ptr() for t in row] for row in buffers]
    expected_real = [torch.full((batch, width), 28, dtype=torch.int32) for _ in buffers]
    for bound in (page - 1, 3 * page + 1, page + 1):
        lengths = torch.full((batch,), bound, dtype=torch.int32).npu()
        module.refresh_draft_metadata(
            tuple(buffers), slots, lengths, table, bound, batch, page, ratio
        )
        for step, outputs in enumerate(buffers):
            length = bound + step + 1
            pages = (length + page - 1) // page
            actual = [t.cpu() for t in outputs]
            expected_real[step][:, :pages] = (
                table.cpu()[slots.cpu(), ::page][:, :pages] // page
            )
            assert [t.data_ptr() for t in outputs] == pointers[step]
            assert torch.equal(
                actual[0], torch.full((batch,), length, dtype=torch.int32)
            )
            assert torch.equal(actual[1], actual[0])
            assert torch.equal(actual[3], expected_real[step])
            assert torch.equal(actual[4], expected_real[step][:, ::ratio] // ratio)
            assert torch.equal(actual[5], torch.arange(1, batch + 1))
            assert torch.equal(
                actual[6], torch.full((batch,), length // ratio, dtype=torch.int64)
            )
            assert torch.equal(
                actual[7], torch.full((batch,), length % ratio, dtype=torch.int64)
            )

    # Reuse the same captured addresses while changing slots and lengths.
    bound = 3 * page + 1
    lengths = torch.full((batch,), bound, dtype=torch.int32).npu()
    module.refresh_draft_metadata(
        tuple(buffers), slots, lengths, table, bound, batch, page, ratio
    )
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        module.refresh_draft_metadata(
            tuple(buffers), slots, lengths, table, bound, batch, page, ratio
        )
    for delta in (1, page - 1, 0):
        lengths.fill_(bound - delta)
        slots.copy_(slots.roll(1))
        graph.replay()
        for step, outputs in enumerate(buffers):
            length = bound - delta + step + 1
            pages = (bound + step + 1 + page - 1) // page
            actual = [t.cpu() for t in outputs]
            expected_real[step][:, :pages] = (
                table.cpu()[slots.cpu(), ::page][:, :pages] // page
            )
            assert [t.data_ptr() for t in outputs] == pointers[step]
            assert torch.equal(
                actual[0], torch.full((batch,), length, dtype=torch.int32)
            )
            assert torch.equal(actual[3], expected_real[step])
            assert torch.equal(actual[4], expected_real[step][:, ::ratio] // ratio)
            assert torch.equal(
                actual[6], torch.full((batch,), length // ratio, dtype=torch.int64)
            )
            assert torch.equal(
                actual[7], torch.full((batch,), length % ratio, dtype=torch.int64)
            )
