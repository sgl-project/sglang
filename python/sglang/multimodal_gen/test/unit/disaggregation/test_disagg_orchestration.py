# SPDX-License-Identifier: Apache-2.0
"""Exercise the real head's transfer protocol with lightweight worker peers."""

import base64
import errno
import json
import pickle
import socket as tcp_socket
import time

import pytest
import torch
import zmq

from sglang.multimodal_gen.configs.sample.wan import WanT2V_1_3B_SamplingParams
from sglang.multimodal_gen.runtime.disaggregation import orchestrator
from sglang.multimodal_gen.runtime.disaggregation.orchestrator import DiffusionServer
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.disaggregation.transport.codec import (
    pack_tensors,
    send_tensors,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.protocol import (
    decode_transfer_msg,
    encode_transfer_msg,
)
from sglang.multimodal_gen.runtime.disaggregation.transport.request import (
    decode_local_reply,
    decode_message,
    encode_message,
    request_types,
)
from sglang.multimodal_gen.runtime.pipelines_core import Req


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("preallocated", [False, True])
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "pickle",
        "unsafe_pickle",
        "empty",
        "batch",
        "invalid_id",
        "duplicate",
        "shape",
        "missing",
        "unidentified",
        "role_error",
        "audio",
        "startup_port",
    ],
)
def test_pipeline_transfer_and_slot_reuse(
    tmp_path, monkeypatch, split, preallocated, fault
):
    """Every hop reaches its owner; repeated requests and errors return capacity."""
    context = zmq.Context()
    sockets = []

    def socket(kind):
        sock = context.socket(kind)
        sock.setsockopt(zmq.RCVTIMEO, 5000)
        sock.setsockopt(zmq.LINGER, 0)
        sockets.append(sock)
        return sock

    def bind(sock):
        port = sock.bind_to_random_port("tcp://127.0.0.1")
        return f"tcp://127.0.0.1:{port}"

    roles = (
        [RoleType.PROMPT_ENCODER, RoleType.IMAGE_ENCODER]
        if split
        else [RoleType.ENCODER]
    )
    roles += [RoleType.DENOISER, RoleType.DECODER]
    work = {role: socket(zmq.PULL) for role in roles}
    endpoints = {role: bind(sock) for role, sock in work.items()}
    holders = [socket(zmq.PULL) for _ in range(6)]
    frontend, *results = [bind(sock) for sock in holders]
    for holder in holders:
        holder.close()
    server = DiffusionServer(
        sampling_params_cls=WanT2V_1_3B_SamplingParams,
        frontend_endpoint=frontend,
        encoder_work_endpoints=[] if split else [endpoints[RoleType.ENCODER]],
        denoiser_work_endpoints=[endpoints[RoleType.DENOISER]],
        decoder_work_endpoints=[endpoints[RoleType.DECODER]],
        encoder_result_endpoint=results[0],
        denoiser_result_endpoint=results[1],
        decoder_result_endpoint=results[2],
        prompt_encoder_work_endpoints=[endpoints[RoleType.PROMPT_ENCODER]]
        if split
        else None,
        image_encoder_work_endpoints=[endpoints[RoleType.IMAGE_ENCODER]]
        if split
        else None,
        prompt_encoder_result_endpoint=results[3],
        image_encoder_result_endpoint=results[4],
    )
    competing_connections = []
    if fault == "startup_port":
        original_get_socket = orchestrator.get_zmq_socket

        def connect_with_competing_source_port(*args, **kwargs):
            if not kwargs["bind"] and not competing_connections:
                connection = tcp_socket.socket()
                try:
                    connection.bind(("127.0.0.1", int(results[2].rsplit(":", 1)[1])))
                except OSError as error:
                    connection.close()
                    if error.errno != errno.EADDRINUSE:
                        raise
                else:
                    connection.connect(("127.0.0.1", int(args[2].rsplit(":", 1)[1])))
                    competing_connections.append(connection)
            return original_get_socket(*args, **kwargs)

        monkeypatch.setattr(
            orchestrator, "get_zmq_socket", connect_with_competing_source_port
        )
    try:
        server.start()
        assert server.wait_ready(5)
        result = {role: socket(zmq.PUSH) for role in roles}
        for role, sock in result.items():
            sock.connect(server._pools[role].result_endpoint)
            sock.send_multipart(
                encode_transfer_msg(
                    dict(
                        msg_type="transfer_register",
                        role=role.value,
                        work_endpoint=endpoints[role],
                        session_id=role.value,
                        pool_ptr=1000,
                        preallocated_slots=[
                            dict(offset=0, size=64, slot_id=0, addr=1000)
                        ]
                        if preallocated
                        else [],
                    )
                )
            )
        deadline = time.monotonic() + 5
        while not all(pool.peers for pool in server._pools.values()):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        client = socket(zmq.REQ)
        client.connect(frontend)
        if fault in ("pickle", "unsafe_pickle", "empty", "batch", "invalid_id"):
            payload = (
                b"invalid pickle"
                if fault == "pickle"
                else encode_message(
                    []
                    if fault == "empty"
                    else [Req(request_id="a"), Req(request_id="b")]
                )
            )
            if fault == "invalid_id":
                invalid = Req(request_id="invalid")
                invalid.request_id = []
                payload = encode_message([invalid])
            if fault == "unsafe_pickle":
                payload = pickle.dumps([Req(prompt="example")])
            client.send(payload)
            error = decode_local_reply(client.recv()).error
            assert error
            assert server._thread.is_alive()
        reference = tmp_path / "head-only.png"
        reference.write_bytes(b"head-local image upload")
        for iteration in range(3 if split else 2):
            request_id = str(iteration)
            image_path = (
                [
                    str(reference),
                    "data:image/png;base64," + "A" * 1024,
                    "https://example.com/reference.png",
                ]
                if iteration
                else None
            )
            client.send(
                encode_message(
                    [
                        Req(
                            sampling_params=WanT2V_1_3B_SamplingParams(),
                            request_id=request_id,
                            prompt="test",
                            image_path=image_path,
                        )
                    ]
                )
            )
            req = decode_message(
                work[roles[0]].recv_multipart()[-1],
                request_types(WanT2V_1_3B_SamplingParams),
            )[0]
            if fault == "duplicate" and iteration == 0:
                duplicate = socket(zmq.REQ)
                duplicate.connect(frontend)
                duplicate.send(encode_message([req]))
                assert (
                    "Duplicate request_id" in decode_local_reply(duplicate.recv()).error
                )
                assert server._tracker.get(request_id) is not None
            if split and image_path:
                assert (
                    base64.b64decode(req.image_path[0].split(",", 1)[1])
                    == reference.read_bytes()
                )
                assert req.image_path[1:] == image_path[1:]
            fail_image = split and iteration == 2
            fail_role = fault == "role_error" and iteration == 0
            active_roles = [
                role for role in roles if image_path or role != RoleType.IMAGE_ENCODER
            ]
            for sender, receiver in zip(active_roles, active_roles[1:]):
                if fail_role and sender == RoleType.DENOISER:
                    send_tensors(
                        result[sender],
                        {},
                        {"request_id": request_id, "_disagg_error": "failed denoiser"},
                    )
                    break
                if sender == RoleType.IMAGE_ENCODER and fail_image:
                    result[sender].send_multipart(
                        encode_transfer_msg(
                            dict(
                                msg_type="transfer_done",
                                request_id=request_id,
                                error="invalid reference",
                            )
                        )
                    )
                    break
                result[sender].send_multipart(
                    encode_transfer_msg(
                        dict(
                            msg_type="transfer_done"
                            if sender == RoleType.DENOISER
                            else "transfer_staged",
                            staged_for_decoder=sender == RoleType.DENOISER,
                            request_id=request_id,
                            data_size=64,
                            manifest={"payload": sender.value},
                            scalar_fields={"seed": 42, "image_path": image_path},
                        )
                    )
                )
                if sender.is_input_encoder:
                    # A duplicate must not enqueue a second transfer or kill the head.
                    result[sender].send_multipart(
                        encode_transfer_msg(
                            dict(
                                msg_type="transfer_staged",
                                request_id=request_id,
                            )
                        )
                    )
                if not preallocated:
                    alloc = decode_transfer_msg(work[receiver].recv_multipart())
                    assert alloc["source_role"] == sender.value
                    result[receiver].send_multipart(
                        encode_transfer_msg(
                            dict(
                                msg_type="transfer_allocated",
                                request_id=request_id,
                                session_id=receiver.value,
                                pool_ptr=1000,
                                slot_offset=0,
                            )
                        )
                    )
                push = decode_transfer_msg(work[sender].recv_multipart())
                assert push["dest_session_id"] == receiver.value
                result[sender].send_multipart(
                    encode_transfer_msg(
                        dict(
                            msg_type="transfer_pushed",
                            request_id=request_id,
                        )
                    )
                )
                result[sender].send_multipart(
                    encode_transfer_msg(
                        dict(
                            msg_type="transfer_pushed",
                            request_id=request_id,
                        )
                    )
                )
                ready = decode_transfer_msg(work[receiver].recv_multipart())
                assert ready["manifest"] == {"payload": sender.value}
                assert ready["scalar_fields"]["seed"] == 42
            fail_output = iteration == 0 and fault in ("shape", "missing")
            if fail_role:
                pass
            elif not fail_image and fail_output:
                metadata, buffers = pack_tensors(
                    {"output": torch.ones(1)}, {"request_id": request_id}
                )
                metadata = json.loads(metadata)
                if fault == "shape":
                    metadata["tensor_descriptors"][0]["shape"] = [2]
                else:
                    metadata["tensor_descriptors"] = []
                    buffers = []
                result[RoleType.DECODER].send_multipart(
                    [
                        json.dumps(metadata).encode(),
                        *[buffer._view for buffer in buffers],
                    ]
                )
            elif not fail_image:
                if fault == "unidentified" and iteration == 0:
                    result[RoleType.DECODER].send_multipart([b"[]"])
                send_tensors(
                    result[RoleType.DECODER],
                    {"audio" if fault == "audio" else "output": torch.ones(1, 3, 2, 2)},
                    {"request_id": request_id},
                )
            output = decode_local_reply(client.recv())
            # the reply can arrive before the head finishes request cleanup
            deadline = time.monotonic() + 5
            while server._tracker.get(request_id) is not None:
                assert time.monotonic() < deadline
                time.sleep(0.01)
            if fail_image:
                assert "invalid reference" in output.error
            elif fail_role:
                assert "failed denoiser" in output.error
            elif fail_output:
                assert output.error
            else:
                assert output.error is None
                torch.testing.assert_close(
                    output.audio if fault == "audio" else output.output,
                    torch.ones(1, 3, 2, 2),
                )
            assert not server._assignments
            expected = [4, 2, 4, 4] if split else [4, 2, 4]
            assert [pool.free_slots[0] for pool in server._pools.values()] == expected
            assert server._thread.is_alive()
            assert not server._pending
            assert not server._transfer_state
            assert server._tracker.snapshot()["total"] == 0
            if preallocated:
                assert all(
                    len(pool.peers[0]["free_preallocated_slots"]) == 1
                    for pool in server._pools.values()
                )
    finally:
        server.stop()
        for connection in competing_connections:
            connection.close()
        for sock in sockets:
            sock.close(linger=0)
        context.destroy(linger=0)


def test_json_nesting_depth_exceeds():
    assert not orchestrator._json_nesting_depth_exceeds(
        b'{"tensor_descriptors": [], "scalar_fields": {"request_id": "r1"}}', 100
    )
    assert orchestrator._json_nesting_depth_exceeds(b"[" * 101, 100)
    assert not orchestrator._json_nesting_depth_exceeds(b"[" * 100, 100)
    # Brackets inside a string literal do not count toward the depth.
    assert not orchestrator._json_nesting_depth_exceeds(
        b'{"scalar_fields": {"request_id": "' + b"[" * 500 + b'"}}', 100
    )
    # Malformed input takes the malformed-frame path too.
    assert orchestrator._json_nesting_depth_exceeds(b"{]", 100)
    assert orchestrator._json_nesting_depth_exceeds(b'"unterminated', 100)


def test_extract_request_id_rejects_deeply_nested_metadata():
    server = object.__new__(DiffusionServer)
    assert server._extract_request_id([b"[" * 2000 + b"]" * 2000]) is None
    assert server._extract_request_id([b"{]"]) is None
    assert server._extract_request_id([]) is None
    valid = json.dumps(
        {"tensor_descriptors": [], "scalar_fields": {"request_id": "req-1"}}
    ).encode()
    assert server._extract_request_id([valid]) == "req-1"
    # Brackets inside the request_id string are data, not nesting.
    deep_string = json.dumps(
        {"tensor_descriptors": [], "scalar_fields": {"request_id": "[" * 2000}}
    ).encode()
    assert server._extract_request_id([deep_string]) == "[" * 2000


def test_handle_role_result_survives_deeply_nested_frame():
    """A deeply nested result frame is a malformed frame, not a loop killer.

    Regression test for #52191: the nested frame used to raise RecursionError
    out of _extract_request_id, escaping the per-request handler and stopping
    the routing loop.
    """
    context = zmq.Context()
    pull = context.socket(zmq.PULL)
    pull.bind("inproc://nested-result-frame")
    push = context.socket(zmq.PUSH)
    push.connect("inproc://nested-result-frame")
    server = object.__new__(DiffusionServer)
    try:
        # Control: a shallow malformed frame is caught and the handler returns.
        push.send(b"{]")
        assert pull.poll(1000)
        server._handle_role_result(pull, RoleType.ENCODER)

        push.send(b"[" * 2000 + b"]" * 2000)
        assert pull.poll(1000)
        server._handle_role_result(pull, RoleType.ENCODER)
    finally:
        push.close(0)
        pull.close(0)
        context.term()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
