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


def test_prealloc_slot_size_preserved_across_recycle():
    """Recycled preallocated slots keep their original capacity across small payloads."""
    from sglang.multimodal_gen.runtime.disaggregation.orchestrator import (
        _TransferRequestState,
    )

    server = object.__new__(DiffusionServer)
    peer_info = {"free_preallocated_slots": []}
    server._pools = {
        RoleType.DENOISER: type("_Pool", (), {"peers": {0: peer_info}})(),
    }
    p2p = _TransferRequestState(
        receiver_role=RoleType.DENOISER,
        receiver_instance=0,
        data_size=64,
        receiver_pool_ptr=1000,
        receiver_slot_offset=128,
        prealloc_slot_id=0,
        prealloc_slot_size=1024,
    )
    server._recycle_prealloc_slot(p2p, RoleType.DENOISER)
    assert peer_info["free_preallocated_slots"] == [
        {"offset": 128, "size": 1024, "slot_id": 0, "addr": 1128}
    ]
    assert p2p.prealloc_slot_id is None
    assert p2p.prealloc_slot_size is None


def test_decoder_result_supports_numpy_and_file_paths():
    """_handle_decoder_result preserves numpy outputs and output_file_paths."""
    import numpy as np

    class _DummyTracker:
        def transition(self, *args, **kwargs):
            pass

        def remove(self, *args, **kwargs):
            pass

    class _DummyFrontend:
        def __init__(self):
            self.sent = []

        def send_multipart(self, parts):
            self.sent.append(pickle.loads(parts[-1]))

    server = object.__new__(DiffusionServer)
    server._assignments = {}
    server._transfer_state = {}
    server._pools = {}
    server._tracker = _DummyTracker()
    server._lock = __import__("threading").Lock()
    server._pending = {"req-np": b"c1", "req-fp": b"c2"}
    server._frontend = _DummyFrontend()

    arr = np.full((1, 2, 4, 4, 3), 7, dtype=np.uint8)
    server._handle_decoder_result(
        {"output": torch.from_numpy(arr)},
        {"request_id": "req-np", "_output_is_numpy": True},
    )
    server._handle_decoder_result(
        {},
        {"request_id": "req-fp", "output_file_paths": ["/tmp/out.mp4"]},
    )

    out_np, out_fp = server._frontend.sent
    assert out_np.error is None
    assert isinstance(out_np.output, np.ndarray)
    np.testing.assert_array_equal(out_np.output, arr)
    assert out_fp.error is None
    assert out_fp.output_file_paths == ["/tmp/out.mp4"]


def test_cpu_transfer_buffer_pin_memory_fallback_and_detach(monkeypatch):
    """CPU TransferTensorBuffer falls back when pin_memory raises and detaches inputs."""
    from sglang.multimodal_gen.runtime.disaggregation.transport.buffer import (
        TransferTensorBuffer,
    )

    real_empty = torch.empty

    def fake_empty(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise RuntimeError("pin_memory unsupported")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fake_empty)
    buf = TransferTensorBuffer(pool_size=2 << 20, device="cpu", role_name="test")
    slot = buf.allocate(64, "r1")
    assert slot is not None
    src = torch.randn(4, 4, requires_grad=True)
    nbytes = buf.write_tensor(slot, src, byte_offset=0, stream=None)
    assert nbytes == src.numel() * src.element_size()
    read_back = buf.read_tensor(slot, list(src.shape), src.dtype, device="cpu")
    torch.testing.assert_close(read_back, src.detach())


def test_server_role_skips_adjust_offload(monkeypatch):
    """GPU-less RoleType.SERVER head node skips _adjust_offload."""
    from sglang.multimodal_gen.runtime.server_args import server_args as sa_mod

    monkeypatch.setattr(sa_mod.current_platform, "is_cpu", lambda: False)
    monkeypatch.setattr(
        sa_mod.current_platform,
        "get_device_total_memory",
        lambda: (_ for _ in ()).throw(AssertionError("should not query GPU memory")),
    )
    sa = object.__new__(sa_mod.ServerArgs)
    sa.disagg_role = RoleType.SERVER
    sa._adjust_offload()


def test_ltx2_refinement_stage_falsy_batch_scheduler(monkeypatch):
    """Falsy batch.scheduler (__len__ == 0) is cloned instead of falling back."""
    from types import SimpleNamespace

    import sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising_av as denoising_av_mod
    from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising_av import (
        LTX2RefinementStage,
    )

    class _EmptyLenScheduler:
        def __init__(self, tag):
            self.tag = tag
            self.sigmas = torch.tensor([1.0, 0.0])

        def __len__(self):
            return 0

    batch_sched = _EmptyLenScheduler("batch")
    stage_sched = _EmptyLenScheduler("stage")
    seen = []

    def stop_after_clone(sched):
        seen.append(sched)
        raise RuntimeError("stop")

    monkeypatch.setattr(denoising_av_mod, "clone_scheduler_runtime", stop_after_clone)
    stage = object.__new__(LTX2RefinementStage)
    stage.scheduler = stage_sched
    stage.sampler_name = "euler"
    stage.distilled_sigmas = torch.tensor([1.0, 0.0])
    stage.transformer = None
    batch = Req(
        request_id="r1",
        latents=torch.zeros(1, 2, 2, 2),
        scheduler=batch_sched,
        timesteps=torch.tensor([1.0]),
        num_inference_steps=1,
    )
    batch.extra["ltx2_phase"] = "stage2"
    batch.extra["disable_stage2_noise"] = True
    server_args = SimpleNamespace(
        pipeline_config=SimpleNamespace(vae_config=SimpleNamespace(arch_config=None))
    )
    try:
        stage.forward(batch, server_args)
    except RuntimeError as exc:
        if str(exc) != "stop":
            raise
    assert seen == [batch_sched]


def test_is_same_host_as_server():
    from types import SimpleNamespace

    from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import (
        _is_same_host_as_server,
    )

    assert _is_same_host_as_server(
        SimpleNamespace(disagg_server_addr="tcp://127.0.0.1:8000")
    )
    assert _is_same_host_as_server(
        SimpleNamespace(
            disagg_server_addr="tcp://192.0.2.10:8000",
            disagg_p2p_hostname="192.0.2.10",
            host=None,
        )
    )
    assert not _is_same_host_as_server(
        SimpleNamespace(
            disagg_server_addr="tcp://198.51.100.20:8000",
            disagg_p2p_hostname="192.0.2.10",
            host="192.0.2.10",
        )
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
