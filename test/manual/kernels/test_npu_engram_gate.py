"""Ascend 950 Engram gate parity after a captured weight update."""

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.srt.hardware_backend.npu.dsv4.model_ops import prepare_engram_gate
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.engram import engram_gate


@pytest.mark.skipif(not is_npu_arch35(), reason="Requires Ascend 950")
@pytest.mark.parametrize("image_token_id", [None, 1])
@torch.inference_mode()
def test_engram_gate_refresh_and_replay(image_token_id):
    torch.manual_seed(42)
    options = dict(device="npu", dtype=torch.bfloat16)
    q = torch.randn(4, 5120, **options)
    k = torch.randn_like(q)
    hidden = torch.randn(8, 4, 5120, **options)
    kv = torch.randn(8, 5 * 5120, **options)
    ids = None if image_token_id is None else torch.arange(8, device="npu")
    gate = prepare_engram_gate(q, k, 1e-6, 1e-6, image_token_id, None)
    assert gate is not None
    gate(hidden, kv, ids)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = gate(hidden, kv, ids)

    for _ in range(2):
        q.neg_()
        if ids is not None:
            ids.copy_(ids.roll(1))
        gate = prepare_engram_gate(q, k, 1e-6, 1e-6, image_token_id, gate)
        graph.replay()
        torch.npu.synchronize()
        expected = engram_gate(hidden, kv, q, k, 1e-6, 1e-6, ids, image_token_id)
        torch.testing.assert_close(output, expected, rtol=0.008, atol=0.008)
        if ids is not None:
            mask = ids == image_token_id
            assert torch.equal(output[mask], hidden[mask])
