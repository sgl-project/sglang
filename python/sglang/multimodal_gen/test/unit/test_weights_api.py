# SPDX-License-Identifier: Apache-2.0
"""A weight endpoint must report a failed scheduler handler, not crash or answer 200.

The scheduler replies `OutputBatch(error=...)` with `output=None` when a handler
raises; every weight route has to turn that reply into an error response that
carries the message.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.multimodal_gen.runtime.entrypoints.post_training import weights_api
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch


@pytest.mark.parametrize(
    "endpoint,body",
    [
        ("/update_weights_from_tensor", {"serialized_named_tensors": ["payload"]}),
        (
            "/update_weights_from_tensor_checker",
            {
                "target_module": "transformer",
                "expected_named_tensors_sha256": {"weight": "0" * 64},
            },
        ),
        ("/get_weights_checksum", {"module_names": ["transformer"]}),
    ],
)
def test_failed_handler_reply_is_reported_with_its_message(endpoint, body):
    async def forward(req):
        return OutputBatch(error="handler raised: out of memory")

    app = FastAPI()
    app.include_router(weights_api.router)
    with patch.object(
        weights_api, "async_scheduler_client", SimpleNamespace(forward=forward)
    ):
        response = TestClient(app).post(endpoint, json=body)

    assert response.status_code == 500
    assert "handler raised: out of memory" in response.text


@pytest.mark.parametrize("as_text", [True, False])
def test_weight_messagepack_round_trip(as_text):
    import torch

    from sglang.multimodal_gen.runtime.post_training.weight_wire import (
        decode_named_tensors,
        encode_named_tensors,
    )
    from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorMetadata

    weights = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    meta = FlattenedTensorMetadata("proj", weights.shape, weights.dtype, 0, 6, 6)
    data = {
        "transformer": [("proj", weights)],
        "bucket": {"flattened_tensor": weights, "metadata": [meta]},
    }
    restored = decode_named_tensors(encode_named_tensors(data, output_str=as_text))
    assert restored["bucket"]["metadata"] == [meta]
    torch.testing.assert_close(restored["transformer"][0][1], weights)
    assert restored["transformer"][0][1] is restored["bucket"]["flattened_tensor"]
    with pytest.raises(ValueError):
        decode_named_tensors(b"legacy-input")


def test_weight_messagepack_rejects_invalid_cuda_view_before_ipc():
    import msgspec

    from sglang.multimodal_gen.runtime.post_training.weight_wire import (
        decode_named_tensors,
    )

    # Two float32 elements cannot fit in four bytes.
    ref = [
        [2],
        0,
        "torch.float32",
        bytes(66),
        4,
        0,
        b"/torch_1_2_3",
        0,
        bytes(64),
        True,
    ]
    payload = msgspec.msgpack.encode(
        {"version": 1, "value": ["list", [["cuda_weight", ref]]]}
    )
    with patch(
        "sglang.multimodal_gen.runtime.distributed.rank_wire.open_peer_tensor"
    ) as open_peer:
        with pytest.raises(ValueError, match="Invalid CUDA weight metadata"):
            decode_named_tensors(payload)
        open_peer.assert_not_called()


def test_shared_weight_failure_skips_broadcast():
    import torch

    from sglang.multimodal_gen.runtime.post_training import weight_wire

    payload = weight_wire.encode_named_tensors([("x", torch.ones(4))])
    group = SimpleNamespace(rank_in_group=1, cpu_group=object())
    with patch.object(
        weight_wire.dist,
        "all_reduce",
        side_effect=lambda status, group: status.fill_(1),
    ):
        with pytest.raises(ValueError, match="Another worker"):
            weight_wire.decode_named_tensors(payload, shared_group=group)
